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

use crate::triton::{
    I64_ARG, bound, launch_act_linear_relu2, native_dtype_code, numel, ptr, ptr_name, row_stride,
};

/// The routed products' MMA tile in weight rows: every module of the library's routed GEMMs,
/// BF16 and NVFP4, is compiled for it (`mEpilogueTileM`).
pub(crate) const TILE_COLUMNS: usize = 128;

/// The token tiles the library's routed GEMMs are compiled for, smallest first.
pub(crate) const TILE_TOKENS: [usize; 5] = [8, 16, 32, 64, 128];

/// The bytes of scratch the library's routed runners take: their workspace holds DeepSeek FP8's
/// row maxima alone (`mUseDeepSeekFp8 = false` here), and the entry refuses a shorter one.
pub(crate) const GEMM_WORKSPACE: usize = 65_536;

/// The imbalance FlashInfer's tile choice allows the busiest expert over the even split of the
/// routes (`flashinfer.utils.calculate_tile_tokens_dim`), as a ratio of tenths: 1.3.
const IMBALANCE_TENTHS: usize = 13;

/// The dynamic shared memory one block of a per-route kernel may take without opting in.
const ROUTES_SHARED: usize = 48 * 1024;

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

/// The tactic of a step of `tokens` rows, `top` routes each, over `held` experts of `width`
/// columns and `hidden` features.
///
/// The tile is [`token_tile`]'s among the tiles the library holds BF16 kernels of for these
/// extents: its kernels of 64 or more rows run in clusters of two alone ([`cluster`]), so over
/// extents no cluster fills the largest tile is 32.
///
/// A step with fewer than one route per expert on average (`routes < held`) would run the
/// smallest 8-row tile mostly empty and pay a sort and a combine for it: it takes the per-route
/// products (`routes.cu`), where their shared memory holds the step's rows.
fn tactic(tokens: usize, top: usize, held: usize, (width, hidden): (usize, usize)) -> Tactic {
    let routes = tokens * top;
    if routes < held && staged(top, (width, hidden)) {
        return Tactic::Routes;
    }

    let tiles = match clustered((width, hidden)) {
        true => &TILE_TOKENS[..],
        false => &TILE_TOKENS[..3],
    };
    // For BF16 routed GEMMs at `routes >= held`, raise the token-tile floor to reduce redundant
    // BF16 weight reads on hot experts under Zipfian routing skew:
    // - `even < 4` (BS=8/16 on Qwen3.6): 16-row `tcgen05` tiles (with `s4` min-SMEM FC2 PDL).
    // - `even >= 4` (BS=32/64 on Qwen3.6): 32-row `tcgen05` tiles (cuts working tiles ~35-42%
    //   under Zipfian skew, saving ~140-168 us/step at BS=32 and BS=64 on GB200).
    let mut tile = token_tile(routes, held, tiles);
    if routes >= held && routes >= 128 {
        let even = routes / held.max(1);
        let floor = if even >= 4 { 32 } else { 16 };
        if tile < floor {
            tile = floor;
        }
    }
    let cluster = cluster(tile, (width, hidden));

    Tactic::Tiles { tile, cluster }
}

/// The sort's token tile of a step of `routes` routes over `held` experts, among `tiles`
/// (ascending): FlashInfer's choice (`flashinfer.utils.calculate_tile_tokens_dim`), the routes
/// the busiest expert is expected to take — the even split `routes / held` scaled by
/// [`IMBALANCE_TENTHS`] and rounded up to a power of two — or the largest tile when it takes
/// more. Sizing against `held` (rank-local experts) preserves wider MMA tiles and 2-CTA cluster
/// execution (`tile >= 64`) on memory-bandwidth-bound quantized MoE blocks, avoiding weight
/// re-reads when Zipfian routing skew sends many tokens to a single held expert.
///
/// The choice reads the bucket's extents alone, never the routing, so every replay of a
/// captured step launches the modules its capture compiled.
pub(crate) fn token_tile(routes: usize, held: usize, tiles: &[usize]) -> usize {
    let even = routes / held.max(1);
    let min_tile = if even >= 4 { 16 } else { 8 };
    let busiest = (even * IMBALANCE_TENTHS / 10)
        .max(1)
        .next_power_of_two()
        .max(min_tile);
    let largest = tiles[tiles.len() - 1];
    tiles
        .iter()
        .copied()
        .find(|tile| *tile >= busiest)
        .unwrap_or(largest)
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
        hlse::kernel_file!("gate_up.cu", "moe/gate_up.cu"),
        hlse::kernel_file!("gate_up.h", "moe/gate_up.h"),
        hlse::kernel_file!("routed_gemm.h", "moe/routed_gemm.h"),
    ],
    module: "build",
};

const DOWN: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("build.py", "moe/down_build.py"),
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

pub(crate) const SHARED_EXPERT: Source = Source::Cuda {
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
        // Spread small/medium decode and verify batches across up to 128 SMs (1 warp/CTA) instead
        // of packing tokens onto a fraction of the GPU.
        let warps: usize = if tokens <= 128 { 1 } else { 4 };
        let live = compute::live_rows()?;
        let mut load = compute::expert_load(a.block)?;

        let constants: [Constant; 4] = [
            ("experts", Value::from(experts)),
            ("top", Value::from(a.top)),
            ("warps", Value::from(warps)),
            ("scores", Value::Text(ptr_name(a.scores.dtype()))),
        ];
        let program = compute::module(TOPK_SOFTMAX, &constants)?;
        let load = match load.handle() {
            0 => Arg::from(0),
            _ => Arg::Write(&mut load),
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
        let warps: usize = if tokens <= 128 { 1 } else { 4 };
        let live = compute::live_rows()?;
        let mut load = compute::expert_load(a.block)?;

        let constants: [Constant; 4] = [
            ("experts", Value::from(experts)),
            ("top", Value::from(a.top)),
            ("warps", Value::from(warps)),
            ("scores", Value::Text(ptr_name(a.scores.dtype()))),
        ];
        let program = compute::module(TOPK_SIGMOID, &constants)?;
        let load = match load.handle() {
            0 => Arg::from(0),
            _ => Arg::Write(&mut load),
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
            _ => tactic(tokens, top, held, (width, hidden)),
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

    // One module of each product for the block's extents and the step's tactic.
    let constants = |rows_of: usize| -> [Constant; 6] {
        [
            ("hidden", Value::from(hidden)),
            ("intermediate", Value::from(rows_of)),
            ("experts", Value::from(held)),
            ("top", Value::from(top)),
            ("tile", Value::from(vec![tile as i64, TILE_COLUMNS as i64])),
            (
                "cluster",
                Value::from(vec![cluster_rows as i64, cluster_columns as i64]),
            ),
        ]
    };
    let dtype = native_dtype_code(DType::Bf16);

    let mut gated = Tensor::temporary(&[rows, width], DType::Bf16);
    let mut workspace = Tensor::temporary(&[GEMM_WORKSPACE], DType::U8);
    let gate_up = compute::module(GATE_UP, &constants(width))?;
    compute::launch(
        &gate_up,
        Grid::linear(1),
        &mut [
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
            Arg::from(tokens),
            Arg::from(rows),
            Arg::from(hidden),
            Arg::from(width),
            Arg::from(held),
            Arg::from(top),
            Arg::from(tile),
            Arg::from(TILE_COLUMNS),
            Arg::from(cluster_rows),
            Arg::from(cluster_columns),
            Arg::from(dtype),
        ],
    )?;
    drop(permuted_to_token);

    let mut products = Tensor::temporary(&[rows, hidden], DType::Bf16);
    let down = compute::module(DOWN, &constants(width))?;
    compute::launch(
        &down,
        Grid::linear(1),
        &mut [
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
            Arg::from(tokens),
            Arg::from(rows),
            Arg::from(hidden),
            Arg::from(width),
            Arg::from(held),
            Arg::from(top),
            Arg::from(tile),
            Arg::from(TILE_COLUMNS),
            Arg::from(cluster_rows),
            Arg::from(cluster_columns),
            Arg::from(dtype),
        ],
    )?;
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
    let tiles = max_tiles(tokens * top, held, tile);
    let rows = tiles * tile;

    let mut sorted = Sorted {
        rows,
        tile_to_expert: Tensor::temporary(&[tiles], DType::U32),
        tile_to_limit: Tensor::temporary(&[tiles], DType::U32),
        expanded_to_permuted: Tensor::temporary(&[tokens, top], DType::U32),
        permuted_to_expanded: Tensor::temporary(&[rows], DType::U32),
        permuted_to_token: Tensor::temporary(&[rows], DType::U32),
        padded: Tensor::temporary(&[1], DType::U32),
        working: Tensor::temporary(&[1], DType::U32),
    };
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
        let constants: [Constant; 7] = [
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

        // Small batches (`tokens <= 8`) stage all gated activations in shared memory and stream
        // `weight` once; narrow (`8 < tokens <= 32`) uses 32x16x64 to double CTA occupancy across
        // SMs (128 CTAs at n=2048); medium (`32 < tokens <= 512`) keeps high-occupancy 32x32x64
        // (9 KiB smem, 512-1024 CTAs at BS=64/128); prefill (`tokens > 512`) uses 64x64x64.
        let small_shared = tokens * k * 2 + tokens * 4;
        let (kernel, shared, grid) = if tokens <= 8 && small_shared <= ROUTES_SHARED {
            (
                "hlse_shared_expert_small_bf16",
                small_shared,
                Grid::new([n.div_ceil(8), 1, 1]),
            )
        } else if tokens <= 32 {
            (
                "hlse_shared_expert_narrow_bf16",
                0,
                Grid::new([n.div_ceil(16), tokens.div_ceil(32), 1]),
            )
        } else if tokens <= 512 {
            (
                "hlse_shared_expert_med_bf16",
                0,
                Grid::new([n.div_ceil(32), tokens.div_ceil(32), 1]),
            )
        } else {
            (
                "hlse_shared_expert_large_bf16",
                0,
                Grid::new([n.div_ceil(64), tokens.div_ceil(64), 1]),
            )
        };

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
/// overlapping the second product (`down`) through Blackwell PDL.
fn combines_shared(
    b: &Block<'_>,
    out: &Tensor,
    (tokens, top): (usize, usize),
    (hidden, shared_k): (usize, usize),
) -> bool {
    top <= 16
        && tokens > 8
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
    if tactic(tokens, top, held, (width, hidden)) == Tactic::Routes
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

        if let Tactic::Tiles { tile, cluster } = tactic(tokens, top, held, (width, hidden))
            && combines_shared(&block, a.out, (tokens, top), (hidden, shared_k))
        {
            // The fused 8-CTA top-k and sort where it serves the step, else `topk_softmax` and
            // the sort.
            let route = || -> Result<(Tensor, Sorted)> {
                if tokens <= 256
                    && top == 8
                    && scores.experts == 256
                    && held <= 256
                    && scores.renormalize
                    && scores.scores.dtype() == DType::Bf16
                {
                    return topk_sort_bf16(&scores, (tokens, top, held), tile);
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

        if let Tactic::Tiles { tile, cluster } = tactic(tokens, top, held, (width, hidden))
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

/// Fused 8-CTA cluster BF16 `topk_softmax` + `sort_routing` for decode/verify batches
/// (`tokens <= 256`, `experts == 256`, `top == 8`, `renormalize == true`), returning
/// `(weights, sorted)` in one PDL cluster launch without materializing an intermediate `ids`
/// tensor in HBM.
fn topk_sort_bf16(
    a: &Scores<'_>,
    (tokens, top, held): (usize, usize, usize),
    tile: usize,
) -> Result<(Tensor, Sorted)> {
    let tiles = max_tiles(tokens * top, held, tile);
    let rows = tiles * tile;
    let mut weights = Tensor::temporary(&[tokens, top], DType::F32);
    let mut sorted = Sorted {
        rows,
        tile_to_expert: Tensor::temporary(&[tiles], DType::U32),
        tile_to_limit: Tensor::temporary(&[tiles], DType::U32),
        expanded_to_permuted: Tensor::temporary(&[tokens, top], DType::U32),
        permuted_to_expanded: Tensor::temporary(&[rows], DType::U32),
        permuted_to_token: Tensor::temporary(&[rows], DType::U32),
        padded: Tensor::temporary(&[1], DType::U32),
        working: Tensor::temporary(&[1], DType::U32),
    };
    let mut load = compute::expert_load(a.block)?;
    let load_arg = match load.handle() {
        0 => Arg::from(0),
        _ => Arg::Write(&mut load),
    };
    let kernel = match tokens {
        0..=32 => "hlse_topk_sort_32_bf16",
        33..=64 => "hlse_topk_sort_64_bf16",
        65..=128 => "hlse_topk_sort_128_bf16",
        _ => "hlse_topk_sort_256_bf16",
    };
    let program = compute::module(TOPK_SORT, &[("KERNEL", Value::Text(kernel))])?;
    compute::launch(
        &program,
        Grid::linear(8),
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
/// A decode or verification step (`tokens <= 512`) starts the shared expert's Tensor-Core product
/// beside the forward (`compute::start`) before `route` sorts the routes, so it runs on the SMs
/// the sort leaves idle, waits for it between the two routed products (`gate_up` and `down`
/// cannot share an SM, so the shared expert is done by then, and waiting there leaves `down` the
/// direct PDL predecessor of the combine), and adds it in a zero-smem, 1-token-per-CTA coalesced
/// `uint4` PDL combine. A larger prefill (`tokens > 512`) adds it in the fused
/// `combine_shared_expert_large_bf16` kernel.
fn tiles_combine_shared<W: Borrow<Tensor>>(
    b: &Block<'_>,
    out: &mut Tensor,
    route: impl FnOnce() -> Result<(W, Sorted)>,
    (tokens, top, held): (usize, usize, usize),
    (width, hidden, shared_k): (usize, usize, usize),
    (tile, (cluster_rows, cluster_columns)): (usize, (usize, usize)),
) -> Result<()> {
    // The shared expert's unrounded FP32 product, `[tokens, hidden]`, for a step that computes
    // it beside the routed experts; the combine kernel reads whole 8-column vectors of it.
    let mut shared_out = (tokens <= 512 && hidden.is_multiple_of(8))
        .then(|| Tensor::temporary(&[tokens, hidden], DType::F32));
    let started = match &mut shared_out {
        Some(buf) => {
            let (kernel, tile_rows) = match tokens {
                0..=128 => ("hlse_shared_expert_write_f32_32", 32),
                _ => ("hlse_shared_expert_write_f32_64", 64),
            };
            let module = compute::module(SHARED_OVERLAP, &[("KERNEL", Value::Text(kernel))])?;
            Some(compute::start(
                &module,
                Grid::new([hidden.div_ceil(tile_rows), tokens.div_ceil(tile_rows), 1]),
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
        None => None,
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
    let constants = |rows_of: usize| -> [Constant; 6] {
        [
            ("hidden", Value::from(hidden)),
            ("intermediate", Value::from(rows_of)),
            ("experts", Value::from(held)),
            ("top", Value::from(top)),
            ("tile", Value::from(vec![tile as i64, TILE_COLUMNS as i64])),
            (
                "cluster",
                Value::from(vec![cluster_rows as i64, cluster_columns as i64]),
            ),
        ]
    };
    let dtype = native_dtype_code(DType::Bf16);

    let mut gated = Tensor::temporary(&[rows, width], DType::Bf16);
    let mut workspace = Tensor::temporary(&[GEMM_WORKSPACE], DType::U8);
    let gate_up = compute::module(GATE_UP, &constants(width))?;
    compute::launch(
        &gate_up,
        Grid::linear(1),
        &mut [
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
            Arg::from(tokens),
            Arg::from(rows),
            Arg::from(hidden),
            Arg::from(width),
            Arg::from(held),
            Arg::from(top),
            Arg::from(tile),
            Arg::from(TILE_COLUMNS),
            Arg::from(cluster_rows),
            Arg::from(cluster_columns),
            Arg::from(dtype),
        ],
    )?;
    drop(permuted_to_token);

    // For under-saturated batches (`tokens <= 128`), the shared expert finishes during `topk_sort`
    // + `gate_up` (FC1), so joining here incurs zero wait and leaves `down` (FC2) as the direct
    // PDL predecessor of `combine`. For saturated batches (`tokens > 128`, e.g. BS=64), joining
    // after `down` avoids stalling FC2 while `shared_expert_write_f32_64` finishes concurrently.
    let started = if tokens <= 128 {
        started.map(compute::Started::wait).transpose()?;
        None
    } else {
        started
    };

    let mut products = Tensor::temporary(&[rows, hidden], DType::Bf16);
    let down = compute::module(DOWN, &constants(width))?;
    compute::launch(
        &down,
        Grid::linear(1),
        &mut [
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
            Arg::from(tokens),
            Arg::from(rows),
            Arg::from(hidden),
            Arg::from(width),
            Arg::from(held),
            Arg::from(top),
            Arg::from(tile),
            Arg::from(TILE_COLUMNS),
            Arg::from(cluster_rows),
            Arg::from(cluster_columns),
            Arg::from(dtype),
        ],
    )?;
    drop((gated, workspace, tile_to_expert, tile_to_limit));
    drop((permuted_to_expanded, padded, working));

    started.map(compute::Started::wait).transpose()?;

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

    let (kernel, grid) = if tokens <= 32 {
        (
            "hlse_combine_shared_expert_narrow_bf16",
            Grid::new([hidden.div_ceil(16), tokens.div_ceil(32), 1]),
        )
    } else if tokens <= 512 {
        (
            "hlse_combine_shared_expert_med_bf16",
            Grid::new([hidden.div_ceil(32), tokens.div_ceil(32), 1]),
        )
    } else {
        (
            "hlse_combine_shared_expert_large_bf16",
            Grid::new([hidden.div_ceil(64), tokens.div_ceil(64), 1]),
        )
    };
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
    use super::max_tiles;

    #[test]
    fn the_sorts_tiles_hold_the_worst_routing() {
        // Every expert one route but the last, which takes the rest.
        assert_eq!(max_tiles(4096, 256, 128), (4096 + 127 * 256) / 128);
        assert_eq!(max_tiles(32, 256, 8), 32);
    }
}
