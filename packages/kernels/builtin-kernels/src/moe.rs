//! Mixture-of-experts kernels: the router's choice of experts (`topk_softmax`), the routed
//! experts' products of a rank's held experts (`fused_moe`), and the gated add that joins a
//! shared expert to them (`sigmoid_gated_add`).
//!
//! `fused_moe` reads a block's BF16 or FP16 stacks in trtllm-gen's `BlockMajorK` layout
//! (`layers::ops::FusedMoe::UP_GATE`, `DOWN`). Over BF16 stacks it computes every step with one
//! of two tactics ([`Tactic`]); over FP16 stacks, for which the routed products' library holds
//! no kernels, with the per-route products alone ([`Experts`]). The tactics are the routed
//! products of trtllm-gen's batched-GEMM library over the routes sorted into tiles of each expert
//! (`moe_sort`, the gated first product, the second product and the weighted combine, the
//! pipeline FlashInfer's and vLLM's trtllm-gen MoE run), or, for a step whose routes cannot fill
//! the smallest tile, the per-route products, which read the stacks in place and need no sort.
//!
//! The routed pipeline's stages that do not depend on the stacks' encoding are shared with the
//! quantized routed experts (`quantized_moe`): the sort ([`sort`], [`Sorted`]), the choice of
//! its tile ([`token_tile`]) and of the products' cluster ([`cluster`]), and the weighted
//! combine ([`combine`]).

use std::borrow::Borrow;

use hlse::compute::{self, Arg, Constant, Grid, Source, Value};
use hlse::kernel::{Kernel, call};
use hlse::tensor::{DType, Tensor};
use hlse::{Error, Result, register};
use layers::ops::{
    ActAndMul, ActAndMulArgs, ActLinear, ActLinearArgs, FusedMoe, FusedMoeArgs, Gemm, GemmArgs,
    RoutedExperts, RoutedExpertsArgs, SharedExpertAdd, SharedExpertAddArgs, SigmoidGatedAdd,
    SigmoidGatedAddArgs, SparseExperts, SparseExpertsArgs, TopkSigmoid, TopkSigmoidArgs,
    TopkSoftmax, TopkSoftmaxArgs, WeightOrder, activation,
};

use crate::gemm::launch_act_linear_relu2;
use crate::triton::{I64_ARG, bound, native_dtype_code, numel, ptr, ptr_name, row_stride};

/// The routed products' MMA tile in weight rows: every module of the library's routed GEMMs,
/// BF16 and NVFP4, is compiled for it (`mEpilogueTileM`).
pub(crate) const TILE_COLUMNS: usize = 128;

/// The token tiles the library's routed GEMMs are compiled for, smallest first.
pub(crate) const TILE_TOKENS: [usize; 5] = [8, 16, 32, 64, 128];

/// The bytes of scratch the library's routed runners take: their workspace holds DeepSeek FP8's
/// row maxima alone (`mUseDeepSeekFp8 = false` here), and the entry refuses a shorter one.
pub(crate) const GEMM_WORKSPACE: usize = 65_536;

/// The dynamic shared memory one block of a per-route kernel may take without opting in.
const ROUTES_SHARED: usize = 48 * 1024;

/// Maximum tokens staged in registers by `hlse_shared_expert_small_bf16`
/// (`shared_expert.cu::kMaxSmallTokens = 8`, half of one `m16n8k16` MMA warp tile).
const SHARED_SMALL_MAX_TOKENS: usize = 8;

/// Hardware cluster and bitmask dimensions of `moe/topk_sort.cu`: an 8-CTA Hopper/Blackwell
/// cluster where each CTA tracks expert presence in one `u32` bitmask (at most 32 tokens/CTA).
const TOPK_SORT_CLUSTER: usize = 8;
const TOPK_SORT_MASK_BITS: usize = u32::BITS as usize;
const TOPK_SORT_MAX_TOKENS: usize = TOPK_SORT_CLUSTER * TOPK_SORT_MASK_BITS;
const TOPK_SORT_EXPERTS: usize = 256;
const TOPK_SORT_TOP: usize = 8;

/// Dynamic shared memory bytes required by `hlse_shared_expert_small_bf16` to stage all
/// `tokens` gated activations (`BF16`) and router sigmoids (`F32`).
const fn small_shared_bytes(tokens: usize, k: usize) -> usize {
    tokens.saturating_mul(k).saturating_mul(2) + tokens.saturating_mul(4)
}

/// Whether `hlse_shared_expert_small_bf16` can stage `tokens` rows of width `k` within its
/// register accumulator bound (`SHARED_SMALL_MAX_TOKENS`) and default shared memory (`ROUTES_SHARED`).
const fn fits_small_shared_expert(tokens: usize, k: usize) -> bool {
    tokens <= SHARED_SMALL_MAX_TOKENS && small_shared_bytes(tokens, k) <= ROUTES_SHARED
}

/// Hardware-derived tile selection for the BF16 shared-expert and fused combine-shared-expert
/// kernels (`shared_expert.cu`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SharedExpertTile {
    /// Weight-streaming small-batch kernel (`tokens <= 8`, stages activations in smem).
    Small { shared_bytes: usize },
    /// 32x16x64 Tensor-Core tile (doubles N-axis CTAs to fill SMs on narrow grids).
    Narrow,
    /// 32x32x64 Tensor-Core tile (balanced occupancy and weight reuse).
    Medium,
    /// 64x64x64 Tensor-Core tile (4x lower weight HBM traffic once the grid saturates SMs).
    Large,
}

impl SharedExpertTile {
    const fn grid(self, tokens: usize, n: usize) -> [usize; 3] {
        match self {
            Self::Small { .. } => [n.div_ceil(8), 1, 1],
            Self::Narrow => [n.div_ceil(16), tokens.div_ceil(32), 1],
            Self::Medium => [n.div_ceil(32), tokens.div_ceil(32), 1],
            Self::Large => [n.div_ceil(64), tokens.div_ceil(64), 1],
        }
    }

    const fn shared_bytes(self) -> usize {
        match self {
            Self::Small { shared_bytes } => shared_bytes,
            Self::Narrow | Self::Medium | Self::Large => 0,
        }
    }

    const fn standalone_kernel(self) -> &'static str {
        match self {
            Self::Small { .. } => "hlse_shared_expert_small_bf16",
            Self::Narrow => "hlse_shared_expert_narrow_bf16",
            Self::Medium => "hlse_shared_expert_med_bf16",
            Self::Large => "hlse_shared_expert_large_bf16",
        }
    }

    const fn combine_kernel(self) -> &'static str {
        match self {
            Self::Small { .. } | Self::Narrow => "hlse_combine_shared_expert_narrow_bf16",
            Self::Medium => "hlse_combine_shared_expert_med_bf16",
            Self::Large => "hlse_combine_shared_expert_large_bf16",
        }
    }
}

/// Selects the BF16 shared-expert tile from the device's multiprocessor count (`sms`) and operand
/// extents `(tokens, n, k)` by minimizing wave-serialized per-K memory traffic
/// `ceil(ctas / sms) * (tile_m + tile_n)` across the compiled Tensor-Core tiles
/// `(32x16, 32x32, 64x64)`, breaking ties in favor of higher SM occupancy (smaller tile).
///
/// When `allow_small` is true and `tokens` fits inside the register-staged weight-streaming
/// kernel (`fits_small_shared_expert`), selects [`SharedExpertTile::Small`].
const fn select_shared_expert_tile(
    tokens: usize,
    n: usize,
    k: usize,
    sms: usize,
    allow_small: bool,
) -> SharedExpertTile {
    if allow_small && fits_small_shared_expert(tokens, k) {
        return SharedExpertTile::Small {
            shared_bytes: small_shared_bytes(tokens, k),
        };
    }

    const fn wave_cost(tokens: usize, n: usize, sms: usize, tile_m: usize, tile_n: usize) -> usize {
        let ctas = n.div_ceil(tile_n).saturating_mul(tokens.div_ceil(tile_m));
        let waves = ctas.div_ceil(sms);
        waves.saturating_mul(tile_m + tile_n)
    }

    let sms = if sms == 0 { 1 } else { sms };
    let narrow = wave_cost(tokens, n, sms, 32, 16);
    let medium = wave_cost(tokens, n, sms, 32, 32);
    let large = wave_cost(tokens, n, sms, 64, 64);

    // Strictly lower wave-serialized traffic wins; ties keep the smaller tile for higher CTA
    // occupancy and finer tail-wave granularity.
    if large < medium && large < narrow {
        SharedExpertTile::Large
    } else if medium < narrow {
        SharedExpertTile::Medium
    } else {
        SharedExpertTile::Narrow
    }
}

/// Compiled warp counts of the two side-stream shared-expert overlap kernels
/// (`shared_overlap.cu` / `shared_overlap_build.py`): 4 warps (128 threads) for 32x32,
/// 8 warps (256 threads) for 64x64.
const SHARED_OVERLAP_32_WARPS: usize = 4;
const SHARED_OVERLAP_64_WARPS: usize = 8;

/// Selects the side-stream shared-expert overlap tile (`32` or `64`) when its Tensor-Core grid
/// fits within the single-SM-wave warp budget (`ctas * warps <= sms * SHARED_OVERLAP_64_WARPS`),
/// picking the tile of lower wave-serialized per-K traffic `ceil(ctas / sms) * (tile_m + tile_n)`
/// (breaking ties in favor of the lighter 4-warp 32x32 tile for higher SM occupancy and faster
/// completion beside `sort` + `gate_up`), or `None` when overlapping would spill past one wave.
const fn select_shared_overlap_tile(
    tokens: usize,
    hidden: usize,
    sms: usize,
) -> Option<(&'static str, usize)> {
    if sms == 0 {
        return None;
    }
    let ctas_32 = hidden.div_ceil(32).saturating_mul(tokens.div_ceil(32));
    let ctas_64 = hidden.div_ceil(64).saturating_mul(tokens.div_ceil(64));
    let fits_32 = ctas_32.saturating_mul(SHARED_OVERLAP_32_WARPS)
        <= sms.saturating_mul(SHARED_OVERLAP_64_WARPS);
    let fits_64 = ctas_64 <= sms;

    let cost_32 = ctas_32.div_ceil(sms).saturating_mul(64);
    let cost_64 = ctas_64.div_ceil(sms).saturating_mul(128);

    if fits_32 && (!fits_64 || cost_32 <= cost_64) {
        return Some(("hlse_shared_expert_write_f32_32", 32));
    }
    if fits_64 {
        return Some(("hlse_shared_expert_write_f32_64", 64));
    }
    None
}

/// Hardware capabilities governing Hopper/Blackwell cluster `topk_sort` launch eligibility.
#[derive(Clone, Copy)]
struct ClusterHardware {
    capable: bool,
    sms: usize,
}

/// Selects the compiled 8-CTA Hopper/Blackwell cluster `topk_sort` variant from hardware
/// capability (`SM >= 9.0`, `sms >= 8`) and the per-CTA `u32` bitmask capacity
/// (`ceil(tokens / 8) <= 32`), or `None` when the step must use `topk_softmax` + `sort`.
const fn select_topk_sort_kernel(
    tokens: usize,
    top: usize,
    experts: usize,
    held: usize,
    renormalize: bool,
    dtype: DType,
    hardware: ClusterHardware,
) -> Option<&'static str> {
    if !hardware.capable
        || hardware.sms < TOPK_SORT_CLUSTER
        || tokens == 0
        || tokens > TOPK_SORT_MAX_TOKENS
        || top != TOPK_SORT_TOP
        || experts != TOPK_SORT_EXPERTS
        || held > TOPK_SORT_EXPERTS
        || !renormalize
        || !matches!(dtype, DType::Bf16)
    {
        return None;
    }
    match tokens.div_ceil(TOPK_SORT_CLUSTER) {
        0..=4 => Some("hlse_topk_sort_32_bf16"),
        5..=8 => Some("hlse_topk_sort_64_bf16"),
        9..=16 => Some("hlse_topk_sort_128_bf16"),
        17..=TOPK_SORT_MASK_BITS => Some("hlse_topk_sort_256_bf16"),
        _ => None,
    }
}

/// How `fused_moe` computes one step of a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tactic {
    /// The per-route products (`moe/routes.cu`).
    Routes,
    /// The routed products over the routes sorted into tiles of `tile` rows of one expert,
    /// launched in thread-block clusters of `cluster`.
    Tiles {
        tile: usize,
        cluster: (usize, usize),
    },
}

/// The tactic of a step of `tokens` rows, `top` routes each, over `held` of a block's `experts`
/// experts of `width` columns and `hidden` features, whose tiles cost what `cost` states.
///
/// A step with fewer than one route per expert on average (`routes < held`) would run the
/// smallest 8-row tile mostly empty and pay a sort and a combine for it: it takes the per-route
/// products (`routes.cu`), where their shared memory holds the step's rows. Any other step takes
/// the routed tile products at the tile [`token_tile`] expects to cost least among
/// [`bf16_tiles`].
///
/// # Errors
///
/// What `cost` refuses (a device whose throughput the hardware description does not state).
fn tactic(
    tokens: usize,
    top: usize,
    (experts, held): (usize, usize),
    (width, hidden): (usize, usize),
    cost: impl FnOnce() -> Result<Option<TileCost>>,
) -> Result<Tactic> {
    let routes = tokens * top;
    if routes < held && staged(top, (width, hidden)) {
        return Ok(Tactic::Routes);
    }

    let tile = choose_tile(routes, experts, bf16_tiles((width, hidden)), cost()?);
    let cluster = cluster(tile, (width, hidden));

    Ok(Tactic::Tiles { tile, cluster })
}

/// The token tiles the library holds BF16 kernels of for experts of `width` columns and `hidden`
/// features: its kernels of 64 or more rows run in clusters of two alone ([`cluster`]), so over
/// extents no cluster fills the largest tile is 32.
fn bf16_tiles((width, hidden): (usize, usize)) -> &'static [usize] {
    match clustered((width, hidden)) {
        true => &TILE_TOKENS[..],
        false => &TILE_TOKENS[..3],
    }
}

/// What one token tile of a routed product costs the device, in seconds: one pass over its
/// expert's weights, which every tile of the expert reads whole whatever its rows, and the
/// arithmetic of each of its rows, a row of padding as much as a route's. A step's products at
/// tile `t` cost `Σ_e ⌈r_e / t⌉ · (pass + t · row)` over the routes `r_e` each held expert takes:
/// the products of a decode step read every held expert's weights at least once, and a larger
/// tile reads an expert's weights fewer times at the price of rows of padding.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct TileCost {
    /// The seconds one pass over an expert's weights takes at the device memory's bandwidth.
    pass: f64,
    /// The seconds one row's multiply-adds take at the tensor cores' dense throughput.
    row: f64,
}

/// The operand format of a routed product's arithmetic, whose tensor-core throughput its rows
/// cost ([`TileCost::of`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Operands {
    Bf16,
    Nvfp4,
}

impl TileCost {
    /// The cost of a tile of a block whose `held` experts' weights are the tensors `weights`
    /// (every byte of them, block scales included), whose products take `row_macs`
    /// multiply-adds a row in `operands`, on the rank's device (`compute::properties`).
    ///
    /// Returns `Ok(None)` when the process serves no GPU (a pure meta host that states no device
    /// properties), letting [`choose_tile`] pick the memory-bounding tile among the valid sizes.
    ///
    /// # Errors
    ///
    /// A visible device whose properties state no bandwidth, or no throughput of `operands`.
    pub(crate) fn of(
        weights: &[&Tensor],
        held: usize,
        row_macs: usize,
        operands: Operands,
    ) -> Result<Option<Self>> {
        let Ok(properties) = compute::properties() else {
            return Ok(None);
        };
        let throughput = match operands {
            Operands::Bf16 => properties.bf16_throughput,
            Operands::Nvfp4 => properties.nvfp4_throughput,
        };
        let (Some(throughput), bandwidth @ 1..) = (throughput, properties.memory_bandwidth) else {
            return Err(Error::new(format!(
                "a routed product's tile is chosen by its cost, and the device of capability \
                 {:?} states {} bytes a second of bandwidth and {throughput:?} {operands:?} \
                 multiply-adds a second",
                properties.capability, properties.memory_bandwidth
            )));
        };

        let bytes: usize = weights
            .iter()
            .map(|weight| numel(&weight.shape()) * weight.dtype().size())
            .sum();
        Ok(Some(Self {
            pass: bytes as f64 / held.max(1) as f64 / bandwidth as f64,
            row: row_macs as f64 / throughput as f64,
        }))
    }

    /// The cost of a BF16 block's tile: its `up_gate` and `down` stacks over `held` experts of
    /// `width` columns and `hidden` features, `3 · width · hidden` multiply-adds a row (the gated
    /// first product's `2 · width` rows and the second's `hidden`).
    fn bf16(
        stacks: [&Tensor; 2],
        held: usize,
        (width, hidden): (usize, usize),
    ) -> Result<Option<Self>> {
        Self::of(&stacks, held, 3 * width * hidden, Operands::Bf16)
    }

    /// The cost of a tile of `rows` rows.
    fn tile(self, rows: usize) -> f64 {
        self.pass + rows as f64 * self.row
    }
}

/// Chooses the routed token tile among `tiles` (ascending): by [`token_tile`] when device
/// properties supply a [`TileCost`], or the largest valid tile when running on a GPU-less meta
/// host (where `max_tiles(routes, held, tile) * tile` is largest, conservatively bounding
/// temporary routing and scratchpad memory).
pub(crate) fn choose_tile(
    routes: usize,
    experts: usize,
    tiles: &[usize],
    cost: Option<TileCost>,
) -> usize {
    match cost {
        Some(cost) => token_tile(routes, experts, tiles, cost),
        None => tiles.last().copied().unwrap_or(TILE_TOKENS[0]),
    }
}

/// The token tile of a step of `routes` routes over a block of `experts` experts, among `tiles`
/// (ascending), chosen before the step's routing is known: the tile of the least expected cost
/// `E[⌈R/t⌉] · cost.tile(t)` for each held expert, where an expert's routes `R` follow the
/// maximum-entropy distribution on `{0, 1, 2, …}` with mean `λ = routes / experts` (the geometric
/// distribution, capturing non-uniform / skewed expert routing with no empirical parameters). Ties
/// take the smaller tile. Every held expert's expectation is the same, so their number scales
/// every tile's cost alike and does not enter the choice.
///
/// The choice reads the bucket's extents alone, never the routing, so every replay of a
/// captured step launches the modules its capture compiled.
pub(crate) fn token_tile(routes: usize, experts: usize, tiles: &[usize], cost: TileCost) -> usize {
    let expected = expected_tiles(routes, experts, tiles);
    let mut chosen = (tiles[0], f64::INFINITY);
    for (&tile, expected) in tiles.iter().zip(expected) {
        let tile_cost = expected * cost.tile(tile);
        if tile_cost < chosen.1 {
            chosen = (tile, tile_cost);
        }
    }
    chosen.0
}

/// `E[⌈R/t⌉]` for each tile `t` of `tiles` (ascending), for the maximum-entropy distribution on
/// `{0, 1, 2, …}` with mean `λ = routes / experts`: `R ~ Geometric` with `P(R = k) = (1 - q) q^k`
/// where `q = λ / (1 + λ)`.
///
/// Because `P(R >= m) = q^m`, the tail-sum identity gives the exact closed form
/// `E[⌈R/t⌉] = Σ_{j >= 0} P(R >= j·t + 1) = q / (1 - q^t) = q / -expm1(t · ln q)`.
fn expected_tiles(routes: usize, experts: usize, tiles: &[usize]) -> Vec<f64> {
    if experts <= 1 {
        // Every route takes the one expert.
        return tiles
            .iter()
            .map(|&tile| routes.div_ceil(tile) as f64)
            .collect();
    }
    if routes == 0 {
        return vec![0.0; tiles.len()];
    }
    let mean = routes as f64 / experts as f64;
    let q = mean / (1.0 + mean);
    // `ln(q) = ln(1 - 1 / (1 + mean))` avoids cancellation when `mean` is large.
    let ln_q = (-1.0 / (1.0 + mean)).ln_1p();
    tiles
        .iter()
        .map(|&tile| q / -(tile as f64 * ln_q).exp_m1())
        .collect()
}

/// Whether a block of experts of `width` columns and `hidden` features fills the MMA of a
/// cluster of two, whose 256 weight rows tile both products' row extents (`2 · width` and
/// `hidden`).
fn clustered((width, hidden): (usize, usize)) -> bool {
    (2 * width).is_multiple_of(256) && hidden.is_multiple_of(256)
}

/// The thread-block cluster the routed products run a token tile of `tile` rows in, rows by
/// columns: two along the rows from 64 rows up where the extents fill it ([`clustered`]), one
/// otherwise.
pub(crate) fn cluster(tile: usize, extents: (usize, usize)) -> (usize, usize) {
    match tile >= 64 && clustered(extents) {
        true => (2, 1),
        false => (1, 1),
    }
}

/// Whether the per-route products serve a block of `width` columns and `hidden` features at
/// `top` routes a token: a token's row and its routes' gated rows fit the shared memory a block
/// takes without opting in, and both extents are whole vectors of eight elements.
fn staged(top: usize, (width, hidden): (usize, usize)) -> bool {
    hidden * 2 <= ROUTES_SHARED
        && routes_down_shared(top, width) <= ROUTES_SHARED
        && hidden.is_multiple_of(8)
        && width.is_multiple_of(8)
}

/// The shared memory of the per-route second product: the token's gated rows, its slots and
/// its weights, in 16-byte units.
fn routes_down_shared(top: usize, width: usize) -> usize {
    (top * width * 2 + top * 8 + 15) & !15
}

/// The most tiles `routes` routes over `held` experts can fill at `tile` rows a tile: every
/// expert but one with a single route and the last with the rest (the bound of FlashInfer's
/// `get_max_num_tiles`), so the sort's buffers hold any routing a captured shape can produce.
pub(crate) fn max_tiles(routes: usize, held: usize, tile: usize) -> usize {
    match routes <= held {
        true => routes,
        false => (routes + (tile - 1) * held) / tile,
    }
}

const TOPK_SOFTMAX: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("build.py", "moe/topk_softmax_build.py"),
        hlse::kernel_file!("topk_softmax.cu", "moe/topk_softmax.cu"),
    ],
    module: "build",
};

const TOPK_SIGMOID: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("build.py", "moe/topk_sigmoid_build.py"),
        hlse::kernel_file!("topk_sigmoid.cu", "moe/topk_sigmoid.cu"),
    ],
    module: "build",
};

const TOPK_SORT: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("build.py", "moe/topk_sort_build.py"),
        hlse::kernel_file!("topk_sort.cu", "moe/topk_sort.cu"),
        hlse::kernel_file!("route_select.cuh", "moe/route_select.cuh"),
    ],
    module: "build",
};

const SORT: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("build.py", "moe/sort_build.py"),
        hlse::kernel_file!("sort.cpp", "moe/sort.cpp"),
        hlse::kernel_file!("sort_routing.cu", "moe/sort_routing.cu"),
        hlse::kernel_file!("sort.h", "moe/sort.h"),
    ],
    module: "build",
};

const GATE_UP: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("build.py", "moe/gate_up_build.py"),
        hlse::kernel_file!("routed_gemm_build.py", "moe/routed_gemm_build.py"),
        hlse::kernel_file!("gate_up.cu", "moe/gate_up.cu"),
        hlse::kernel_file!("gate_up.h", "moe/gate_up.h"),
        hlse::kernel_file!("routed_gemm.h", "moe/routed_gemm.h"),
    ],
    module: "build",
};

const DOWN: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("build.py", "moe/down_build.py"),
        hlse::kernel_file!("routed_gemm_build.py", "moe/routed_gemm_build.py"),
        hlse::kernel_file!("down.cu", "moe/down.cu"),
        hlse::kernel_file!("down.h", "moe/down.h"),
        hlse::kernel_file!("routed_gemm.h", "moe/routed_gemm.h"),
    ],
    module: "build",
};

const COMBINE: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("build.py", "moe/combine_build.py"),
        hlse::kernel_file!("combine.cpp", "moe/combine.cpp"),
        hlse::kernel_file!("combine.h", "moe/combine.h"),
    ],
    module: "build",
};

const ROUTES: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("build.py", "moe/routes_build.py"),
        hlse::kernel_file!("routes.cu", "moe/routes.cu"),
    ],
    module: "build",
};

const SHARED_EXPERT: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("build.py", "moe/shared_expert_build.py"),
        hlse::kernel_file!("shared_expert.cu", "moe/shared_expert.cu"),
    ],
    module: "build",
};

const SHARED_OVERLAP: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("build.py", "moe/shared_overlap_build.py"),
        hlse::kernel_file!("shared_overlap.cu", "moe/shared_overlap.cu"),
    ],
    module: "build",
};

const SIGMOID_GATED_ADD: Source = Source::Triton {
    files: &[hlse::kernel_file!(
        "sigmoid_gated_add.py",
        "moe/sigmoid_gated_add.py"
    )],
    module: "sigmoid_gated_add",
    kernel: "_sigmoid_gated_add_kernel",
};

/// The storage kind the router kernel reads a score element as.
fn score_kind(dtype: DType) -> Result<usize> {
    match dtype {
        DType::F32 => Ok(0),
        DType::Bf16 => Ok(1),
        DType::F16 => Ok(2),
        other => Err(Error::new(format!(
            "the routers read f32, bf16 or f16 scores, not {}",
            other.name()
        ))),
    }
}

/// `topk_softmax` (`moe/topk_softmax.cu`): one warp a token; the step's live rows bound the
/// expert load it counts.
struct Router;

impl Kernel<TopkSoftmax> for Router {
    fn launch(&self, a: TopkSoftmaxArgs<'_>) -> Result<()> {
        let tokens = a.scores.len();
        let experts = a.scores.width();
        if tokens == 0 || experts == 0 {
            return Ok(());
        }
        // Spread small/medium decode and verify batches across available SMs (1 warp/CTA) instead
        // of packing tokens onto a fraction of the GPU.
        let warps: usize = if tokens <= crate::triton::multiprocessors().unwrap_or(1) {
            1
        } else {
            4
        };
        let live = compute::live_rows()?;
        let mut load = compute::expert_load(a.block)?;

        let constants: [Constant; 4] = [
            ("experts", Value::from(experts)),
            ("top", Value::from(a.top)),
            ("warps", Value::from(warps)),
            ("scores", Value::Text(ptr_name(a.scores.dtype()))),
        ];
        let program = compute::module(TOPK_SOFTMAX, &constants)?;
        let load = if load.is_bound() {
            Arg::Write(&mut load)
        } else {
            Arg::from(0)
        };
        compute::launch(
            &program,
            Grid::linear(tokens.div_ceil(warps)),
            &mut [
                Arg::Read(a.scores),
                Arg::from(score_kind(a.scores.dtype())?),
                Arg::from(row_stride(a.scores)),
                Arg::from(tokens),
                Arg::from(experts),
                Arg::from(a.top),
                Arg::from(usize::from(a.renormalize)),
                Arg::Write(a.ids),
                Arg::Write(a.weights),
                Arg::Read(a.slots),
                bound(&live),
                load,
            ],
        )
    }
}

/// `topk_sigmoid` (`moe/topk_sigmoid.cu`): one warp a token, as `topk_softmax`; the step's live
/// rows bound the expert load it adds.
pub(crate) struct SigmoidRouter;

impl Kernel<TopkSigmoid> for SigmoidRouter {
    fn launch(&self, a: TopkSigmoidArgs<'_>) -> Result<()> {
        let tokens = a.scores.len();
        let experts = a.scores.width();
        if a.bias.shape() != [experts] || a.bias.dtype() != DType::F32 {
            return Err(Error::new(format!(
                "topk_sigmoid's bias is [{experts}] F32, not {:?} {}",
                a.bias.shape(),
                a.bias.dtype().name()
            )));
        }
        if a.weights.dtype() != DType::F32 || a.ids.shape() != [tokens, a.top] {
            return Err(Error::new(format!(
                "topk_sigmoid writes [{tokens}, {}] U32 ids and F32 weights, not {:?} and {}",
                a.top,
                a.ids.shape(),
                a.weights.dtype().name()
            )));
        }
        if tokens == 0 || experts == 0 {
            return Ok(());
        }
        let warps: usize = if tokens <= crate::triton::multiprocessors().unwrap_or(1) {
            1
        } else {
            4
        };
        let live = compute::live_rows()?;
        let mut load = compute::expert_load(a.block)?;

        let constants: [Constant; 4] = [
            ("experts", Value::from(experts)),
            ("top", Value::from(a.top)),
            ("warps", Value::from(warps)),
            ("scores", Value::Text(ptr_name(a.scores.dtype()))),
        ];
        let program = compute::module(TOPK_SIGMOID, &constants)?;
        let load = if load.is_bound() {
            Arg::Write(&mut load)
        } else {
            Arg::from(0)
        };
        compute::launch(
            &program,
            Grid::linear(tokens.div_ceil(warps)),
            &mut [
                Arg::Read(a.scores),
                Arg::from(score_kind(a.scores.dtype())?),
                Arg::from(row_stride(a.scores)),
                Arg::from(tokens),
                Arg::from(experts),
                Arg::from(a.top),
                Arg::from(usize::from(a.renormalize)),
                Arg::from(a.scale),
                Arg::from(usize::from(a.rounded)),
                Arg::Read(a.bias),
                Arg::Write(a.ids),
                Arg::Write(a.weights),
                Arg::Read(a.slots),
                bound(&live),
                load,
            ],
        )
    }
}

/// `fused_moe` over BF16 or FP16 stacks in the routed products' layout, with activations of the
/// stacks' type.
///
/// BF16 takes the step's [`tactic`]. FP16 takes the per-route products at every step: the pinned
/// trtllm-gen batched-GEMM library holds no routed product of FP16 operands (its FP16 kernels
/// write FP16 from FP8 or FP4 operands), so no routed tile serves FP16 stacks.
struct Experts;

impl Kernel<FusedMoe> for Experts {
    fn launch(&self, a: FusedMoeArgs<'_>) -> Result<()> {
        let tokens = a.hidden.len();
        let hidden = a.hidden.width();
        let top = a.ids.width();
        let [held, gated, contraction] = a.up_gate.shape()[..] else {
            return Err(Error::new(format!(
                "fused_moe's up_gate stack is [held, 2 · width, hidden], not {:?}",
                a.up_gate.shape()
            )));
        };
        let width = gated / 2;
        if a.down.shape() != [held, hidden, width] || contraction != hidden {
            return Err(Error::new(format!(
                "fused_moe's stacks {:?} and {:?} over rows of {hidden}",
                a.up_gate.shape(),
                a.down.shape()
            )));
        }
        if a.activation != activation::SILU {
            return Err(Error::new(
                "fused_moe's 16-bit products gate with silu (SwiGLU) alone",
            ));
        }
        let dtype = a.up_gate.dtype();
        let operands = [a.hidden.dtype(), a.down.dtype(), a.out.dtype()];
        if !matches!(dtype, DType::Bf16 | DType::F16) || operands.iter().any(|&of| of != dtype) {
            return Err(Error::new(format!(
                "fused_moe's stacks are {dtype:?}, its hidden rows, down stack and output \
                 {operands:?}: BF16 or FP16 throughout expected"
            )));
        }
        if tokens == 0 || top == 0 {
            return Ok(());
        }

        let tactic = match dtype {
            DType::F16 if staged(top, (width, hidden)) => Tactic::Routes,
            DType::F16 => {
                return Err(Error::new(format!(
                    "fused_moe's FP16 products run per route, which stage a token's {hidden} \
                     features and its {top} routes' {width} columns in {ROUTES_SHARED} bytes"
                )));
            }
            _ => tactic(tokens, top, (a.experts, held), (width, hidden), || {
                TileCost::bf16([a.up_gate, a.down], held, (width, hidden))
            })?,
        };
        match tactic {
            Tactic::Routes => routes(a, (tokens, top, held), (width, hidden)),
            Tactic::Tiles { tile, cluster } => {
                tiles(a, (tokens, top, held), (width, hidden), (tile, cluster))
            }
        }
    }
}

/// The per-route products: every route's gated first product, then each token's weighted sum
/// of its routes' second products, in the stacks' element type.
fn routes(
    a: FusedMoeArgs<'_>,
    (tokens, top, held): (usize, usize, usize),
    (width, hidden): (usize, usize),
) -> Result<()> {
    let routes = tokens * top;
    let dtype = a.hidden.dtype();
    let (up_gate_kernel, down_kernel) = match dtype {
        DType::F16 => ("hlse_routes_up_gate_f16", "hlse_routes_down_f16"),
        _ => ("hlse_routes_up_gate_bf16", "hlse_routes_down_bf16"),
    };
    let mut gated = Tensor::temporary(&[routes, width], dtype);
    let up_gate = compute::module(
        ROUTES,
        &[
            ("KERNEL", Value::Text(up_gate_kernel)),
            ("SHARED", Value::from(hidden * 2)),
        ],
    )?;
    compute::launch(
        &up_gate,
        Grid::new([width.div_ceil(8), routes, 1]),
        &mut [
            Arg::Read(a.hidden),
            Arg::Read(a.up_gate),
            Arg::Read(a.ids),
            Arg::Write(&mut gated),
            Arg::from(tokens),
            Arg::from(top),
            Arg::from(hidden),
            Arg::from(width),
            Arg::from(a.first),
            Arg::from(held),
        ],
    )?;

    let down = compute::module(
        ROUTES,
        &[
            ("KERNEL", Value::Text(down_kernel)),
            ("SHARED", Value::from(routes_down_shared(top, width))),
        ],
    )?;
    compute::launch(
        &down,
        Grid::new([hidden.div_ceil(16), tokens, 1]),
        &mut [
            Arg::Read(&gated),
            Arg::Read(a.down),
            Arg::Read(a.ids),
            Arg::Read(a.weights),
            Arg::Write(a.out),
            Arg::from(tokens),
            Arg::from(top),
            Arg::from(hidden),
            Arg::from(width),
            Arg::from(a.first),
            Arg::from(held),
        ],
    )
}

/// The routed products over the routes sorted into tiles of `tile` rows: the sort, the gated
/// first product, the second product and the weighted combine.
fn tiles(
    a: FusedMoeArgs<'_>,
    (tokens, top, held): (usize, usize, usize),
    (width, hidden): (usize, usize),
    (tile, (cluster_rows, cluster_columns)): (usize, (usize, usize)),
) -> Result<()> {
    let Sorted {
        rows,
        tile_to_expert,
        tile_to_limit,
        expanded_to_permuted,
        permuted_to_expanded,
        permuted_to_token,
        padded,
        working,
    } = sort(a.ids, a.weights, a.live, (a.experts, a.first, held), tile)?;

    let constants = routed_gemm_constants(
        (hidden, width, held, top),
        (tile, (cluster_rows, cluster_columns)),
        None,
    );
    let tactic = || {
        routed_gemm_tactic(
            (tokens, rows),
            (hidden, width, held, top),
            (tile, (cluster_rows, cluster_columns)),
        )
    };
    let dtype = native_dtype_code(DType::Bf16);

    let mut gated = Tensor::temporary(&[rows, width], DType::Bf16);
    let mut workspace = Tensor::temporary(&[GEMM_WORKSPACE], DType::U8);
    let gate_up = compute::module(GATE_UP, &constants)?;
    let mut arguments = vec![
        Arg::Read(a.hidden),
        Arg::Read(a.up_gate),
        Arg::Read(&tile_to_expert),
        Arg::Read(&tile_to_limit),
        Arg::Read(&permuted_to_token),
        Arg::Read(&working),
        Arg::Read(&padded),
        Arg::Write(&mut gated),
        Arg::Write(&mut workspace),
        Arg::from(GEMM_WORKSPACE),
    ];
    arguments.extend(tactic());
    arguments.push(Arg::from(dtype));
    compute::launch(&gate_up, Grid::linear(1), &mut arguments)?;
    drop(permuted_to_token);

    let mut products = Tensor::temporary(&[rows, hidden], DType::Bf16);
    let down = compute::module(DOWN, &constants)?;
    let mut arguments = vec![
        Arg::Read(&gated),
        Arg::Read(a.down),
        Arg::Read(&tile_to_expert),
        Arg::Read(&tile_to_limit),
        Arg::Read(&permuted_to_expanded),
        Arg::Read(&working),
        Arg::Read(&padded),
        Arg::Write(&mut products),
        Arg::Write(&mut workspace),
        Arg::from(GEMM_WORKSPACE),
    ];
    arguments.extend(tactic());
    arguments.push(Arg::from(dtype));
    compute::launch(&down, Grid::linear(1), &mut arguments)?;
    drop((gated, workspace, tile_to_expert, tile_to_limit));
    drop((permuted_to_expanded, padded, working));

    combine(&products, &expanded_to_permuted, a.weights, a.out)
}

/// One step's routes sorted into tiles of one held expert each (TensorRT-LLM's routing
/// pipeline, `moe/sort*`): the maps every routed product reads its rows through, sized for the
/// worst routing of the step's extents ([`max_tiles`]) so a captured graph replays any routing.
pub(crate) struct Sorted {
    /// The permuted rows the maps hold: `max_tiles · tile`.
    pub(crate) rows: usize,
    /// `[tiles]` U32: the held expert (`slot − first`) whose routes a tile's rows are.
    pub(crate) tile_to_expert: Tensor,
    /// `[tiles]` U32: the permuted row a tile's live rows end at.
    pub(crate) tile_to_limit: Tensor,
    /// `[tokens, top]` U32: each route's permuted row, `-1` for a route this rank does not hold
    /// and `-2` for a route of a row past the live ones.
    pub(crate) expanded_to_permuted: Tensor,
    /// `[rows]` U32: each permuted row's route (`token · top + k`).
    pub(crate) permuted_to_expanded: Tensor,
    /// `[rows]` U32: each permuted row's token, `-1` on a tile's padding.
    pub(crate) permuted_to_token: Tensor,
    /// `[1]` U32: the permuted rows of the tiles that hold routes, which bounds the products' rows.
    pub(crate) padded: Tensor,
    /// `[1]` U32: the tiles that hold routes.
    pub(crate) working: Tensor,
}

impl Sorted {
    /// Allocates the seven routing maps sized for the worst-case tile count of `(tokens, top, held, tile)`.
    pub(crate) fn allocate(tokens: usize, top: usize, held: usize, tile: usize) -> Self {
        let tiles = max_tiles(tokens * top, held, tile);
        let rows = tiles * tile;
        Self {
            rows,
            tile_to_expert: Tensor::temporary(&[tiles], DType::U32),
            tile_to_limit: Tensor::temporary(&[tiles], DType::U32),
            expanded_to_permuted: Tensor::temporary(&[tokens, top], DType::U32),
            permuted_to_expanded: Tensor::temporary(&[rows], DType::U32),
            permuted_to_token: Tensor::temporary(&[rows], DType::U32),
            padded: Tensor::temporary(&[1], DType::U32),
            working: Tensor::temporary(&[1], DType::U32),
        }
    }
}

/// Shared compile constants for TensorRT-LLM routed GEMM modules (`moe.rs` and `quantized_moe.rs`).
pub(crate) fn routed_gemm_constants(
    (hidden, intermediate, held, top): (usize, usize, usize, usize),
    (tile, (cluster_rows, cluster_columns)): (usize, (usize, usize)),
    activation: Option<&'static str>,
) -> Vec<Constant> {
    let mut constants: Vec<Constant> = vec![
        ("hidden", Value::from(hidden)),
        ("intermediate", Value::from(intermediate)),
        ("experts", Value::from(held)),
        ("top", Value::from(top)),
        ("tile", Value::from(vec![tile as i64, TILE_COLUMNS as i64])),
        (
            "cluster",
            Value::from(vec![cluster_rows as i64, cluster_columns as i64]),
        ),
    ];
    if let Some(activation) = activation {
        constants.push(("activation", Value::Text(activation)));
    }
    constants
}

/// Shared trailing extent and tactic launch arguments for TensorRT-LLM routed GEMM launches.
pub(crate) fn routed_gemm_tactic(
    (tokens, rows): (usize, usize),
    (hidden, intermediate, held, top): (usize, usize, usize, usize),
    (tile, (cluster_rows, cluster_columns)): (usize, (usize, usize)),
) -> [Arg<'static>; 10] {
    [
        Arg::from(tokens),
        Arg::from(rows),
        Arg::from(hidden),
        Arg::from(intermediate),
        Arg::from(held),
        Arg::from(top),
        Arg::from(tile),
        Arg::from(TILE_COLUMNS),
        Arg::from(cluster_rows),
        Arg::from(cluster_columns),
    ]
}

/// Sorts the routes `ids` (`[tokens, top]` U32 slots, with their `weights`) of the leading
/// `live` rows (every row when unbound) into tiles of `tile` rows, over the `held` experts of
/// slots `first .. first + held` of a block of `experts` slots.
pub(crate) fn sort(
    ids: &Tensor,
    weights: &Tensor,
    live: &Tensor,
    (experts, first, held): (usize, usize, usize),
    tile: usize,
) -> Result<Sorted> {
    let (tokens, top) = (ids.len(), ids.width());
    let mut sorted = Sorted::allocate(tokens, top, held, tile);
    let program = compute::module(SORT, &[])?;
    compute::launch(
        &program,
        Grid::linear(1),
        &mut [
            Arg::Read(ids),
            Arg::Read(weights),
            Arg::Write(&mut sorted.tile_to_expert),
            Arg::Write(&mut sorted.tile_to_limit),
            Arg::Write(&mut sorted.expanded_to_permuted),
            Arg::Write(&mut sorted.permuted_to_expanded),
            Arg::Write(&mut sorted.padded),
            Arg::Write(&mut sorted.working),
            Arg::from(tokens),
            Arg::from(top),
            Arg::from(experts),
            Arg::from(held),
            Arg::from(first),
            Arg::from(tile),
            Arg::from(native_dtype_code(weights.dtype())),
            bound(live),
            Arg::Write(&mut sorted.permuted_to_token),
        ],
    )?;
    Ok(sorted)
}

/// Writes each token's weighted sum of its routes' rows of `products` (`[permuted rows, hidden]`,
/// one unweighted product a route, read through the sort's `expanded_to_permuted`) into `out`
/// (`[tokens, hidden]`, `products`' type): summed in route order in FP32 and rounded once. A
/// route the sort gave no row (its slot is another rank's) adds nothing, so a token none of
/// whose routes this rank holds gets zeros.
pub(crate) fn combine(
    products: &Tensor,
    expanded_to_permuted: &Tensor,
    weights: &Tensor,
    out: &mut Tensor,
) -> Result<()> {
    let (tokens, top) = (weights.len(), weights.width());
    let (hidden, rows) = (out.width(), products.len());
    let dtype = native_dtype_code(products.dtype());
    let out_dtype = native_dtype_code(out.dtype());
    let program = compute::module(COMBINE, &[])?;
    compute::launch(
        &program,
        Grid::linear(1),
        &mut [
            Arg::Read(products),
            Arg::Write(out),
            Arg::Read(expanded_to_permuted),
            Arg::Read(weights),
            Arg::from(tokens),
            Arg::from(top),
            Arg::from(hidden),
            Arg::from(rows),
            Arg::from(dtype),
            Arg::from(native_dtype_code(weights.dtype())),
            Arg::from(out_dtype),
            Arg::from(0),
        ],
    )
}

/// `sigmoid_gated_add`: one program a row's block of columns.
struct GatedAdd;

impl Kernel<SigmoidGatedAdd> for GatedAdd {
    fn launch(&self, a: SigmoidGatedAddArgs<'_>) -> Result<()> {
        const MAX_BLOCK: usize = 1024;
        let shape = a.target.shape();
        let rows = a.target.len();
        let columns = a.target.width();
        if numel(&shape) == 0 {
            return Ok(());
        }
        let block = columns.max(1).next_power_of_two().min(MAX_BLOCK);
        let constants: [Constant; 8] = [
            ("target_ptr", ptr(a.target.dtype())),
            ("update_ptr", ptr(a.update.dtype())),
            (
                "gate_ptr",
                Value::Type {
                    name: ptr_name(a.gate.dtype()),
                    aligned: false,
                },
            ),
            (
                "columns",
                Value::Type {
                    name: "i32",
                    aligned: columns.is_multiple_of(16),
                },
            ),
            ("gate_stride", I64_ARG),
            ("BLOCK", Value::from(block)),
            ("PDL", Value::Bool(true)),
            ("num_warps", Value::Integer(4)),
        ];
        let program = compute::module(SIGMOID_GATED_ADD, &constants)?;
        compute::launch(
            &program,
            Grid::new([columns.div_ceil(block), rows, 1]),
            &mut [
                Arg::Write(a.target),
                Arg::Read(a.update),
                Arg::Read(a.gate),
                Arg::from(columns),
                Arg::from(row_stride(a.gate)),
            ],
        )
    }
}

/// `shared_expert_add`: fuses `silu(gate) * up`, dense down projection, and
/// `target += sigmoid(router_gate) * update` into one BF16 CUDA kernel launch.
struct SharedExpert;

impl Kernel<SharedExpertAdd> for SharedExpert {
    fn launch(&self, a: SharedExpertAddArgs<'_>) -> Result<()> {
        let tokens = a.gate.len();
        let k = a.gate.width();
        let n = a.weight.len();
        if tokens == 0 || k == 0 || n == 0 {
            return Ok(());
        }
        if a.up.shape() != [tokens, k]
            || a.weight.shape() != [n, k]
            || a.target.shape() != [tokens, n]
            || a.router_gate.len() != tokens
        {
            return Err(Error::new(format!(
                "shared_expert_add: shape mismatch gate={:?} up={:?} router_gate={:?} weight={:?} target={:?}",
                a.gate.shape(),
                a.up.shape(),
                a.router_gate.shape(),
                a.weight.shape(),
                a.target.shape(),
            )));
        }
        if a.gate.dtype() != DType::Bf16
            || a.up.dtype() != DType::Bf16
            || a.router_gate.dtype() != DType::Bf16
            || a.weight.dtype() != DType::Bf16
            || a.target.dtype() != DType::Bf16
        {
            return Err(Error::new("shared_expert_add requires BF16 operands"));
        }
        if !k.is_multiple_of(16) || !n.is_multiple_of(8) {
            return Err(Error::new(format!(
                "shared_expert_add requires k % 16 == 0 and n % 8 == 0, got k={k}, n={n}"
            )));
        }

        let gate_stride = row_stride(a.gate);
        let up_stride = row_stride(a.up);
        let router_gate_stride = row_stride(a.router_gate);

        let sms = crate::triton::multiprocessors().unwrap_or(1);
        let tile = select_shared_expert_tile(tokens, n, k, sms, true);
        let kernel = tile.standalone_kernel();
        let shared = tile.shared_bytes();
        let grid = Grid::new(tile.grid(tokens, n));

        let module = compute::module(
            SHARED_EXPERT,
            &[
                ("KERNEL", Value::Text(kernel)),
                ("SHARED", Value::from(shared)),
            ],
        )?;
        compute::launch(
            &module,
            grid,
            &mut [
                Arg::Read(a.gate),
                Arg::Read(a.up),
                Arg::Read(a.router_gate),
                Arg::Read(a.weight),
                Arg::Write(a.target),
                Arg::from(tokens),
                Arg::from(k),
                Arg::from(n),
                Arg::from(gate_stride),
                Arg::from(up_stride),
                Arg::from(router_gate_stride),
            ],
        )
    }
}

/// The operands of a step's routed experts and the sigmoid-gated shared expert beside them,
/// whatever chose the step's routes (`sparse_experts`, `routed_experts`).
struct Block<'a> {
    hidden: &'a Tensor,
    up_gate: &'a Tensor,
    down: &'a Tensor,
    shared_gate: &'a Tensor,
    shared_up: &'a Tensor,
    router_gate: &'a Tensor,
    shared_down: &'a Tensor,
    live: &'a Tensor,
    experts: usize,
    first: usize,
    activation: usize,
}

/// The extents of a [`Block`]'s step writing `out`: `(tokens, held, width, hidden, shared_k)`.
///
/// # Errors
///
/// Operands of mismatched extents, or an activation other than SwiGLU, which the BF16 products
/// alone gate with.
fn extents(name: &str, b: &Block<'_>, out: &Tensor) -> Result<(usize, usize, usize, usize, usize)> {
    let tokens = b.hidden.len();
    let hidden = b.hidden.width();
    let shared_k = b.shared_gate.width();
    let [held, gated, contraction] = b.up_gate.shape()[..] else {
        return Err(Error::new(format!(
            "{name}' up_gate stack is [held, 2 · width, hidden], not {:?}",
            b.up_gate.shape()
        )));
    };
    let width = gated / 2;
    if b.down.shape() != [held, hidden, width]
        || contraction != hidden
        || b.shared_up.shape() != [tokens, shared_k]
        || b.shared_down.shape() != [hidden, shared_k]
        || b.router_gate.len() != tokens
        || out.shape() != [tokens, hidden]
    {
        return Err(Error::new(format!(
            "{name} shape mismatch: hidden={:?} up_gate={:?} down={:?} shared_gate={:?} shared_up={:?} shared_down={:?} out={:?}",
            b.hidden.shape(),
            b.up_gate.shape(),
            b.down.shape(),
            b.shared_gate.shape(),
            b.shared_up.shape(),
            b.shared_down.shape(),
            out.shape(),
        )));
    }
    if b.activation != activation::SILU {
        return Err(Error::new(format!(
            "{name}' BF16 products gate with silu (SwiGLU) alone"
        )));
    }
    Ok((tokens, held, width, hidden, shared_k))
}

/// Whether a tiled step's shared expert joins the routed products in the Tensor-Core combine
/// ([`tiles_combine_shared`]): `moeUnpermute` fused into the shared expert's epilogue with
/// shared-memory staging and 128-bit coalesced `uint4` loads and stores, the shared-expert MMA
/// overlapping the second product (`down`) through Programmatic Dependent Launch (PDL).
fn combines_shared(
    b: &Block<'_>,
    out: &Tensor,
    (tokens, top): (usize, usize),
    (hidden, shared_k): (usize, usize),
) -> bool {
    top <= 16
        && !fits_small_shared_expert(tokens, shared_k)
        && shared_k.is_multiple_of(16)
        && hidden.is_multiple_of(8)
        && b.shared_gate.dtype() == DType::Bf16
        && b.shared_up.dtype() == DType::Bf16
        && b.router_gate.dtype() == DType::Bf16
        && b.shared_down.dtype() == DType::Bf16
        && out.dtype() == DType::Bf16
}

/// The products of a step over its chosen routes `ids` and `weights` (`[tokens, top]`, as
/// `topk_softmax` writes them) where the tiled combine does not serve: on [`Tactic::Routes`],
/// the per-route products with the shared expert fused into the second product's epilogue where
/// its shared memory holds a token's gated rows and shared columns; otherwise `fused_moe` and
/// `shared_expert_add`.
fn chosen_shared(
    b: &Block<'_>,
    out: &mut Tensor,
    (ids, weights): (&Tensor, &Tensor),
    (tokens, top, held): (usize, usize, usize),
    (width, hidden, shared_k): (usize, usize, usize),
) -> Result<()> {
    let down_shared_smem = ((top * width + shared_k) * 2 + top * 8 + 4 + 15) & !15;
    let cost = || TileCost::bf16([b.up_gate, b.down], held, (width, hidden));
    if tactic(tokens, top, (b.experts, held), (width, hidden), cost)? == Tactic::Routes
        && shared_k.is_multiple_of(8)
        && down_shared_smem <= ROUTES_SHARED
    {
        return routes_shared(
            b,
            out,
            (ids, weights),
            (tokens, top, held),
            (width, hidden, shared_k),
            down_shared_smem,
        );
    }
    Experts.launch(FusedMoeArgs {
        hidden: b.hidden,
        up_gate: b.up_gate,
        down: b.down,
        ids,
        weights,
        live: b.live,
        experts: b.experts,
        first: b.first,
        activation: b.activation,
        out,
    })?;
    SharedExpert.launch(SharedExpertAddArgs {
        gate: b.shared_gate,
        up: b.shared_up,
        router_gate: b.router_gate,
        weight: b.shared_down,
        target: out,
    })
}

/// `sparse_experts`: fused routing, routed BF16 experts, and sigmoid-gated shared expert.
///
/// - On `Tactic::Routes` (small decode/verify steps), fuses the shared expert's down projection
///   directly into `hlse_routes_down_shared_bf16`, eliminating the separate `shared_expert_add`
///   launch and output round-trip.
/// - On `Tactic::Tiles` (medium/large decode/verify/prefill steps), runs `Experts`
///   (`sort -> gate_up -> down -> combine` via `moeUnpermute`) followed by PDL-overlapped
///   `SharedExpert` (`shared_expert_add`).
struct SparseExpertsKernel;

impl Kernel<SparseExperts> for SparseExpertsKernel {
    fn launch(&self, a: SparseExpertsArgs<'_>) -> Result<()> {
        let block = Block {
            hidden: a.hidden,
            up_gate: a.up_gate,
            down: a.down,
            shared_gate: a.shared_gate,
            shared_up: a.shared_up,
            router_gate: a.router_gate,
            shared_down: a.shared_down,
            live: a.live,
            experts: a.experts,
            first: a.first,
            activation: a.activation,
        };
        let (tokens, held, width, hidden, shared_k) = extents("sparse_experts", &block, a.out)?;
        let top = a.top;
        if tokens == 0 || top == 0 {
            return Ok(());
        }
        let scores = Scores {
            scores: a.scores,
            slots: a.slots,
            live: a.live,
            block: a.block,
            renormalize: a.renormalize,
            experts: a.experts,
            first: a.first,
        };

        let cost = || TileCost::bf16([a.up_gate, a.down], held, (width, hidden));
        if let Tactic::Tiles { tile, cluster } =
            tactic(tokens, top, (a.experts, held), (width, hidden), cost)?
            && combines_shared(&block, a.out, (tokens, top), (hidden, shared_k))
        {
            // The fused 8-CTA Hopper/Blackwell cluster top-k and sort where hardware capability
            // and the per-CTA 32-bit bitmask serve the step, else `topk_softmax` and `sort`.
            let route = || -> Result<(Tensor, Sorted)> {
                let hardware = ClusterHardware {
                    capable: crate::triton::capability_at_least(9, 0),
                    sms: crate::triton::multiprocessors().unwrap_or(0),
                };
                if let Some(kernel) = select_topk_sort_kernel(
                    tokens,
                    top,
                    scores.experts,
                    held,
                    scores.renormalize,
                    scores.scores.dtype(),
                    hardware,
                ) {
                    return topk_sort_bf16(kernel, &scores, (tokens, top, held), tile);
                }
                let (ids, weights) = choose(&scores, (tokens, top))?;
                let held_slots = (scores.experts, scores.first, held);
                let sorted = sort(&ids, &weights, scores.live, held_slots, tile)?;
                Ok((weights, sorted))
            };
            return tiles_combine_shared(
                &block,
                a.out,
                route,
                (tokens, top, held),
                (width, hidden, shared_k),
                (tile, cluster),
            );
        }

        let (ids, weights) = choose(&scores, (tokens, top))?;
        chosen_shared(
            &block,
            a.out,
            (&ids, &weights),
            (tokens, top, held),
            (width, hidden, shared_k),
        )
    }
}

/// What `sparse_experts` chooses a step's routes from: the router's scores and what its router
/// reads beside them.
struct Scores<'a> {
    scores: &'a Tensor,
    slots: &'a Tensor,
    live: &'a Tensor,
    block: &'a str,
    renormalize: bool,
    experts: usize,
    first: usize,
}

/// `topk_softmax` over a `sparse_experts` step's scores: its `[tokens, top]` slots and weights.
fn choose(a: &Scores<'_>, (tokens, top): (usize, usize)) -> Result<(Tensor, Tensor)> {
    let mut ids = Tensor::temporary(&[tokens, top], DType::U32);
    let mut weights = Tensor::temporary(&[tokens, top], DType::F32);
    Router.launch(TopkSoftmaxArgs {
        scores: a.scores,
        top,
        renormalize: a.renormalize,
        slots: a.slots,
        block: a.block,
        ids: &mut ids,
        weights: &mut weights,
    })?;
    Ok((ids, weights))
}

/// `routed_experts`: `sparse_experts` over routes a router outside the operator chose
/// (`[tokens, top]` slots and weights, as `topk_softmax` writes them), each step computed as
/// `sparse_experts` computes it from its own router's routes: on a tiled step the shared expert
/// started beside the sort of the routes on the rank, the routed tile products and the combine
/// that adds the shared expert ([`tiles_combine_shared`]); otherwise [`chosen_shared`].
///
/// The routes are read as data: the sort and the per-route products bound every slot by the
/// held slots, so routes of any value, such as those naming slots another rank holds, address
/// nothing outside the step's tensors.
struct RoutedExpertsKernel;

impl Kernel<RoutedExperts> for RoutedExpertsKernel {
    fn launch(&self, a: RoutedExpertsArgs<'_>) -> Result<()> {
        let block = Block {
            hidden: a.hidden,
            up_gate: a.up_gate,
            down: a.down,
            shared_gate: a.shared_gate,
            shared_up: a.shared_up,
            router_gate: a.router_gate,
            shared_down: a.shared_down,
            live: a.live,
            experts: a.experts,
            first: a.first,
            activation: a.activation,
        };
        let (tokens, held, width, hidden, shared_k) = extents("routed_experts", &block, a.out)?;
        let top = a.ids.width();
        if a.ids.shape() != [tokens, top]
            || a.weights.shape() != [tokens, top]
            || a.ids.dtype() != DType::U32
            || a.weights.dtype() != DType::F32
        {
            return Err(Error::new(format!(
                "routed_experts' routes are [{tokens}, top] U32 ids and F32 weights, not {:?} {} \
                 and {:?} {}",
                a.ids.shape(),
                a.ids.dtype().name(),
                a.weights.shape(),
                a.weights.dtype().name(),
            )));
        }
        if tokens == 0 || top == 0 {
            return Ok(());
        }

        let cost = || TileCost::bf16([a.up_gate, a.down], held, (width, hidden));
        if let Tactic::Tiles { tile, cluster } =
            tactic(tokens, top, (a.experts, held), (width, hidden), cost)?
            && combines_shared(&block, a.out, (tokens, top), (hidden, shared_k))
        {
            let (ids, weights, live) = (a.ids, a.weights, a.live);
            let route = || -> Result<(&Tensor, Sorted)> {
                let sorted = sort(ids, weights, live, (a.experts, a.first, held), tile)?;
                Ok((weights, sorted))
            };
            return tiles_combine_shared(
                &block,
                a.out,
                route,
                (tokens, top, held),
                (width, hidden, shared_k),
                (tile, cluster),
            );
        }
        chosen_shared(
            &block,
            a.out,
            (a.ids, a.weights),
            (tokens, top, held),
            (width, hidden, shared_k),
        )
    }
}

/// Fused 8-CTA cluster BF16 `topk_softmax` + `sort_routing` for Hopper/Blackwell batches that
/// fit the per-CTA `u32` bitmask ([`select_topk_sort_kernel`]), returning `(weights, sorted)` in
/// one PDL cluster launch without materializing an intermediate `ids` tensor in HBM.
fn topk_sort_bf16(
    kernel: &'static str,
    a: &Scores<'_>,
    (tokens, top, held): (usize, usize, usize),
    tile: usize,
) -> Result<(Tensor, Sorted)> {
    let mut weights = Tensor::temporary(&[tokens, top], DType::F32);
    let mut sorted = Sorted::allocate(tokens, top, held, tile);
    let mut load = compute::expert_load(a.block)?;
    let load_arg = if load.is_bound() {
        Arg::Write(&mut load)
    } else {
        Arg::from(0)
    };
    let program = compute::module(TOPK_SORT, &[("KERNEL", Value::Text(kernel))])?;
    compute::launch(
        &program,
        Grid::linear(TOPK_SORT_CLUSTER),
        &mut [
            Arg::Read(a.scores),
            bound(a.slots),
            bound(a.live),
            load_arg,
            Arg::Write(&mut weights),
            Arg::Write(&mut sorted.tile_to_expert),
            Arg::Write(&mut sorted.tile_to_limit),
            Arg::Write(&mut sorted.expanded_to_permuted),
            Arg::Write(&mut sorted.permuted_to_expanded),
            Arg::Write(&mut sorted.permuted_to_token),
            Arg::Write(&mut sorted.padded),
            Arg::Write(&mut sorted.working),
            Arg::from(row_stride(a.scores)),
            Arg::from(tokens),
            Arg::from(held),
            Arg::from(a.first),
            Arg::from(tile),
        ],
    )?;
    Ok((weights, sorted))
}

/// Routed BF16 tile products over a step's routes sorted by `route` (their weights and
/// [`Sorted`] maps), combined with the sigmoid-gated shared expert.
///
/// When the shared expert's Tensor-Core grid fits within one hardware SM wave on the device, it
/// starts beside the forward (`compute::start`) before `route` sorts the routes so it runs on SMs
/// the sort leaves idle, completes by the end of `gate_up` (leaving `down` as the direct PDL
/// predecessor of the combine), and adds into the routed products in a zero-smem coalesced `uint4`
/// PDL combine. Larger grids add the shared expert in the fused `SHARED_EXPERT` combine kernel.
fn tiles_combine_shared<W: Borrow<Tensor>>(
    b: &Block<'_>,
    out: &mut Tensor,
    route: impl FnOnce() -> Result<(W, Sorted)>,
    (tokens, top, held): (usize, usize, usize),
    (width, hidden, shared_k): (usize, usize, usize),
    (tile, (cluster_rows, cluster_columns)): (usize, (usize, usize)),
) -> Result<()> {
    let sms = crate::triton::multiprocessors().unwrap_or(0);
    let overlap = hidden
        .is_multiple_of(8)
        .then(|| select_shared_overlap_tile(tokens, hidden, sms))
        .flatten();

    // The shared expert's unrounded FP32 product, `[tokens, hidden]`, for a step whose
    // Tensor-Core grid fits within one SM wave beside the routed experts.
    let mut shared_out = overlap.map(|_| Tensor::temporary(&[tokens, hidden], DType::F32));
    let started = match (overlap, &mut shared_out) {
        (Some((overlap_kernel, tile_rows)), Some(buf)) => {
            let grid_x = hidden.div_ceil(tile_rows);
            let grid_y = tokens.div_ceil(tile_rows);
            let module =
                compute::module(SHARED_OVERLAP, &[("KERNEL", Value::Text(overlap_kernel))])?;
            Some(compute::start(
                &module,
                Grid::new([grid_x, grid_y, 1]),
                vec![
                    Arg::Read(b.shared_gate),
                    Arg::Read(b.shared_up),
                    Arg::Read(b.router_gate),
                    Arg::Read(b.shared_down),
                    Arg::Write(buf),
                    Arg::from(tokens),
                    Arg::from(shared_k),
                    Arg::from(hidden),
                    Arg::from(row_stride(b.shared_gate)),
                    Arg::from(row_stride(b.shared_up)),
                    Arg::from(row_stride(b.router_gate)),
                ],
            )?)
        }
        _ => None,
    };

    let (weights, sorted) = route()?;
    let weights = weights.borrow();
    let Sorted {
        rows,
        tile_to_expert,
        tile_to_limit,
        expanded_to_permuted,
        permuted_to_expanded,
        permuted_to_token,
        padded,
        working,
    } = sorted;
    let constants = routed_gemm_constants(
        (hidden, width, held, top),
        (tile, (cluster_rows, cluster_columns)),
        None,
    );
    let tactic = || {
        routed_gemm_tactic(
            (tokens, rows),
            (hidden, width, held, top),
            (tile, (cluster_rows, cluster_columns)),
        )
    };
    let dtype = native_dtype_code(DType::Bf16);

    let mut gated = Tensor::temporary(&[rows, width], DType::Bf16);
    let mut workspace = Tensor::temporary(&[GEMM_WORKSPACE], DType::U8);
    let gate_up = compute::module(GATE_UP, &constants)?;
    let mut arguments = vec![
        Arg::Read(b.hidden),
        Arg::Read(b.up_gate),
        Arg::Read(&tile_to_expert),
        Arg::Read(&tile_to_limit),
        Arg::Read(&permuted_to_token),
        Arg::Read(&working),
        Arg::Read(&padded),
        Arg::Write(&mut gated),
        Arg::Write(&mut workspace),
        Arg::from(GEMM_WORKSPACE),
    ];
    arguments.extend(tactic());
    arguments.push(Arg::from(dtype));
    compute::launch(&gate_up, Grid::linear(1), &mut arguments)?;
    drop(permuted_to_token);

    // Because `started` is only launched when its grid fits inside a single hardware SM wave, it
    // finishes during `topk_sort` + `gate_up`, leaving `down` as the direct PDL predecessor of
    // `combine`.
    started.map(compute::Started::wait).transpose()?;

    let mut products = Tensor::temporary(&[rows, hidden], DType::Bf16);
    let down = compute::module(DOWN, &constants)?;
    let mut arguments = vec![
        Arg::Read(&gated),
        Arg::Read(b.down),
        Arg::Read(&tile_to_expert),
        Arg::Read(&tile_to_limit),
        Arg::Read(&permuted_to_expanded),
        Arg::Read(&working),
        Arg::Read(&padded),
        Arg::Write(&mut products),
        Arg::Write(&mut workspace),
        Arg::from(GEMM_WORKSPACE),
    ];
    arguments.extend(tactic());
    arguments.push(Arg::from(dtype));
    compute::launch(&down, Grid::linear(1), &mut arguments)?;
    drop((gated, workspace, tile_to_expert, tile_to_limit));
    drop((permuted_to_expanded, padded, working));

    if let Some(buf) = &shared_out {
        let module = compute::module(
            SHARED_OVERLAP,
            &[("KERNEL", Value::Text("hlse_combine_add_f32_bf16"))],
        )?;
        // One CTA a token and 512 columns (64 threads of eight columns each).
        return compute::launch(
            &module,
            Grid::new([hidden.div_ceil(512), tokens, 1]),
            &mut [
                Arg::Read(&products),
                Arg::Read(&expanded_to_permuted),
                Arg::Read(weights),
                Arg::Read(buf),
                Arg::Write(out),
                Arg::from(tokens),
                Arg::from(hidden),
                Arg::from(top),
            ],
        );
    }

    let tile = select_shared_expert_tile(tokens, hidden, shared_k, sms.max(1), false);
    let kernel = tile.combine_kernel();
    let grid = Grid::new(tile.grid(tokens, hidden));
    let module = compute::module(
        SHARED_EXPERT,
        &[("KERNEL", Value::Text(kernel)), ("SHARED", Value::from(0))],
    )?;
    compute::launch(
        &module,
        grid,
        &mut [
            Arg::Read(b.shared_gate),
            Arg::Read(b.shared_up),
            Arg::Read(b.router_gate),
            Arg::Read(b.shared_down),
            Arg::Read(&products),
            Arg::Read(&expanded_to_permuted),
            Arg::Read(weights),
            Arg::Write(out),
            Arg::from(tokens),
            Arg::from(shared_k),
            Arg::from(hidden),
            Arg::from(top),
            Arg::from(row_stride(b.shared_gate)),
            Arg::from(row_stride(b.shared_up)),
            Arg::from(row_stride(b.router_gate)),
        ],
    )
}

/// Per-route BF16 routed products with the shared expert fused into the down-projection epilogue.
fn routes_shared(
    b: &Block<'_>,
    out: &mut Tensor,
    (ids, weights): (&Tensor, &Tensor),
    (tokens, top, held): (usize, usize, usize),
    (width, hidden, shared_k): (usize, usize, usize),
    down_shared_smem: usize,
) -> Result<()> {
    let mut gated = Tensor::temporary(&[tokens * top, width], DType::Bf16);
    let up_gate = compute::module(
        ROUTES,
        &[
            ("KERNEL", Value::Text("hlse_routes_up_gate_bf16")),
            ("SHARED", Value::from(hidden * 2)),
        ],
    )?;
    let down = compute::module(
        ROUTES,
        &[
            ("KERNEL", Value::Text("hlse_routes_down_shared_bf16")),
            ("SHARED", Value::from(down_shared_smem)),
        ],
    )?;

    compute::launch(
        &up_gate,
        Grid::new([width.div_ceil(8), tokens * top, 1]),
        &mut [
            Arg::Read(b.hidden),
            Arg::Read(b.up_gate),
            Arg::Read(ids),
            Arg::Write(&mut gated),
            Arg::from(tokens),
            Arg::from(top),
            Arg::from(hidden),
            Arg::from(width),
            Arg::from(b.first),
            Arg::from(held),
        ],
    )?;
    compute::launch(
        &down,
        Grid::new([hidden.div_ceil(16), tokens, 1]),
        &mut [
            Arg::Read(&gated),
            Arg::Read(b.down),
            Arg::Read(ids),
            Arg::Read(weights),
            Arg::Read(b.shared_gate),
            Arg::Read(b.shared_up),
            Arg::Read(b.router_gate),
            Arg::Read(b.shared_down),
            Arg::Write(out),
            Arg::from(tokens),
            Arg::from(top),
            Arg::from(hidden),
            Arg::from(width),
            Arg::from(shared_k),
            Arg::from(b.first),
            Arg::from(held),
            Arg::from(row_stride(b.shared_gate)),
            Arg::from(row_stride(b.shared_up)),
            Arg::from(row_stride(b.router_gate)),
        ],
    )
}

/// `act_linear`: ungated activation followed by dense linear projection (`out = act(input) @ W`
/// when `transposed`, else `act(input) @ W^T`) via PDL CUDA `act_and_mul` + cuBLASLt `gemm`.
struct BuiltinActLinear;

impl Kernel<ActLinear> for BuiltinActLinear {
    fn launch(&self, a: ActLinearArgs<'_>) -> Result<()> {
        let [tokens, k] = a.input.shape()[..] else {
            return Err(Error::new(format!(
                "act_linear: input is {:?}, [tokens, k] expected",
                a.input.shape()
            )));
        };
        let n = if a.transposed {
            let [wk, wn] = a.weight.shape()[..] else {
                return Err(Error::new(format!(
                    "act_linear: transposed weight is {:?}, [{k}, n] expected",
                    a.weight.shape()
                )));
            };
            if wk != k {
                return Err(Error::new(format!(
                    "act_linear: transposed weight [{wk}, {wn}] does not match k={k}"
                )));
            }
            wn
        } else {
            let [wn, wk] = a.weight.shape()[..] else {
                return Err(Error::new(format!(
                    "act_linear: weight is {:?}, [n, {k}] expected",
                    a.weight.shape()
                )));
            };
            if wk != k {
                return Err(Error::new(format!(
                    "act_linear: weight [{wn}, {wk}] does not match k={k}"
                )));
            }
            wn
        };
        if a.out.shape() != [tokens, n] {
            return Err(Error::new(format!(
                "act_linear: out is {:?}, [{tokens}, {n}] expected",
                a.out.shape()
            )));
        }
        if tokens == 0 || k == 0 || n == 0 {
            return Ok(());
        }

        if a.activation == activation::RELU2
            && matches!(a.input.dtype(), DType::Bf16 | DType::F32)
            && a.weight.dtype() == DType::Bf16
            && a.out.dtype() == DType::Bf16
            && a.input.strides().last() == Some(&1)
            && a.weight.strides().last() == Some(&1)
            && a.out.strides().last() == Some(&1)
        {
            return launch_act_linear_relu2(a.input, a.weight, a.out, a.transposed, 1.0);
        }

        let unbound = Tensor::unbound();
        let mut activated = Tensor::unbound();
        call::<ActAndMul>(ActAndMulArgs {
            gate: a.input,
            value: &unbound,
            activation: a.activation,
            stepwise: 0,
            out: &mut activated,
        })?;
        call::<Gemm>(GemmArgs {
            input: &activated,
            weight: a.weight,
            bias: None,
            alpha: 1.0,
            order: if a.transposed {
                WeightOrder::KxN
            } else {
                WeightOrder::NxK
            },
            out: a.out,
        })
    }
}

pub(crate) fn register() {
    register::kernel::<TopkSoftmax>("", Router);
    register::kernel::<TopkSigmoid>("", SigmoidRouter);
    register::kernel::<FusedMoe>("bf16", Experts);
    register::kernel::<FusedMoe>("f16", Experts);
    register::kernel::<SparseExperts>("bf16", SparseExpertsKernel);
    register::kernel::<RoutedExperts>("bf16", RoutedExpertsKernel);
    register::kernel::<SigmoidGatedAdd>("", GatedAdd);
    register::kernel::<SharedExpertAdd>("", SharedExpert);
    register::kernel::<ActLinear>("", BuiltinActLinear);
}

#[cfg(test)]
mod tests {
    use hlse::tensor::DType;

    use super::{
        ClusterHardware, SharedExpertTile, TILE_TOKENS, TileCost, expected_tiles, max_tiles,
        select_shared_expert_tile, select_shared_overlap_tile, select_topk_sort_kernel, token_tile,
    };

    #[test]
    fn expected_tiles_are_the_geometric_expectation_of_the_tiles_filled() {
        // One expert takes every route.
        assert_eq!(expected_tiles(100, 1, &[8, 32]), vec![13.0, 4.0]);
        // Zero routes fill zero tiles.
        assert_eq!(expected_tiles(0, 256, &[8, 32]), vec![0.0, 0.0]);
        // For mean λ = 1 (q = 1/2): E[⌈R/1⌉] = E[R] = 1, and E[⌈R/2⌉] = (1/2) / (1 - 1/4) = 2/3.
        let expected = expected_tiles(2, 2, &[1, 2]);
        assert!((expected[0] - 1.0).abs() < 1e-12);
        assert!((expected[1] - 2.0 / 3.0).abs() < 1e-12);
        // Very large tile approaches P(R >= 1) = q = λ / (1 + λ).
        let expected = expected_tiles(64, 256, &[128]);
        let q = 0.25 / 1.25;
        assert!((expected[0] - q).abs() < 1e-12);
    }

    #[test]
    fn the_host_tile_is_the_least_expected_cost() {
        // A pass over an expert of 128 columns and 2048 features (1.5 MiB of BF16 weights over
        // both products) at 8.18 TB/s, and its row of 786432 multiply-adds at 1.19e15 a second.
        let cost = TileCost {
            pass: 192.2e-9,
            row: 0.66e-9,
        };
        // 256 rows of 8 routes over 256 experts (mean 8 routes/expert): under skewed routing,
        // 32-row tiles avoid splitting hot experts across multiple weight passes.
        assert_eq!(token_tile(2048, 256, &TILE_TOKENS, cost), 32);
        // At 4 routes/expert, 16-row tiles avoid splitting moderately hot experts.
        assert_eq!(token_tile(1024, 256, &TILE_TOKENS, cost), 16);
        // Every route on one expert fills the largest tile best.
        assert_eq!(token_tile(4096, 1, &TILE_TOKENS, cost), 128);
    }

    #[test]
    fn the_sorts_tiles_hold_the_worst_routing() {
        // Every expert one route but the last, which takes the rest.
        assert_eq!(max_tiles(4096, 256, 128), (4096 + 127 * 256) / 128);
        assert_eq!(max_tiles(32, 256, 8), 32);
    }

    #[test]
    fn shared_expert_tile_derives_from_sm_waves_and_shape() {
        // Small batch fits register/smem weight-streaming kernel when allowed.
        assert!(matches!(
            select_shared_expert_tile(8, 2048, 1024, 148, true),
            SharedExpertTile::Small { .. }
        ));
        // On 148 SMs at n=2048: narrow doubles occupancy at 16..=32, medium fills 1 wave at 64,
        // and large wins on multi-wave batches.
        assert_eq!(
            select_shared_expert_tile(16, 2048, 1024, 148, true),
            SharedExpertTile::Narrow
        );
        assert_eq!(
            select_shared_expert_tile(32, 2048, 1024, 148, true),
            SharedExpertTile::Narrow
        );
        assert_eq!(
            select_shared_expert_tile(64, 2048, 1024, 148, true),
            SharedExpertTile::Medium
        );
        assert_eq!(
            select_shared_expert_tile(512, 2048, 1024, 148, true),
            SharedExpertTile::Large
        );
        // On a smaller GPU (64 SMs), 64 CTAs of 32x32 already fill every SM at tokens=16.
        assert_eq!(
            select_shared_expert_tile(16, 2048, 1024, 64, true),
            SharedExpertTile::Medium
        );
        // On a wider hidden dimension (n=8192 on 148 SMs), 32x32 avoids over-splitting N.
        assert_eq!(
            select_shared_expert_tile(16, 8192, 1024, 148, true),
            SharedExpertTile::Medium
        );
    }

    #[test]
    fn shared_overlap_tile_respects_single_sm_wave() {
        // Up to 128 tokens at hidden=2048 on 148 SMs: the 4-warp 32x32 grid fits within the
        // 8-warp-per-SM wave budget (<= 296 CTAs) with lower or equal wave-serialized traffic.
        assert_eq!(
            select_shared_overlap_tile(32, 2048, 148),
            Some(("hlse_shared_expert_write_f32_32", 32))
        );
        assert_eq!(
            select_shared_overlap_tile(64, 2048, 148),
            Some(("hlse_shared_expert_write_f32_32", 32))
        );
        assert_eq!(
            select_shared_overlap_tile(128, 2048, 148),
            Some(("hlse_shared_expert_write_f32_32", 32))
        );
        // At 256 tokens, 32x32 spills past the wave budget (512 > 296) while 64x64 fits in 1 wave.
        assert_eq!(
            select_shared_overlap_tile(256, 2048, 148),
            Some(("hlse_shared_expert_write_f32_64", 64))
        );
        // Too many CTAs to fit in one wave on 32 SMs -> falls back to fused combine.
        assert_eq!(select_shared_overlap_tile(256, 4096, 32), None);
    }

    #[test]
    fn topk_sort_enforces_cluster_capability_and_bitmask_bounds() {
        let hopper_plus = ClusterHardware {
            capable: true,
            sms: 148,
        };
        let pre_hopper = ClusterHardware {
            capable: false,
            sms: 148,
        };
        assert_eq!(
            select_topk_sort_kernel(32, 8, 256, 64, true, DType::Bf16, hopper_plus),
            Some("hlse_topk_sort_32_bf16")
        );
        assert_eq!(
            select_topk_sort_kernel(256, 8, 256, 256, true, DType::Bf16, hopper_plus),
            Some("hlse_topk_sort_256_bf16")
        );
        // SM < 9.0 lacks thread-block clusters / DSMEM.
        assert_eq!(
            select_topk_sort_kernel(32, 8, 256, 64, true, DType::Bf16, pre_hopper),
            None
        );
        // Exceeds 8 CTAs * 32 bitmask slots.
        assert_eq!(
            select_topk_sort_kernel(257, 8, 256, 64, true, DType::Bf16, hopper_plus),
            None
        );
    }
}
