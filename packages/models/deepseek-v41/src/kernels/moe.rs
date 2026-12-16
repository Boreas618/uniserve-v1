//! Routed FP4 and shared MXFP8 MoE kernels: routing, alignment, packed expert GEMMs, and combine.

use hlse::compute::{self, Arg, Constant, Grid, Source, Value};
use hlse::kernel::Kernel;
use hlse::tensor::{DType, Tensor};
use hlse::{Error, Result, register};

use super::{
    Param, ROUTED_EXPERT_ALIGN, ROUTED_HIDDEN, ROUTED_MAX_EXPERTS, ROUTED_MAX_TOKENS,
    ROUTED_MAX_TOP, ROUTED_SLICE, ROUTER_RECORD_TOKENS, SHARED_OVERLAP_TCGEN05_BM,
    SHARED_OVERLAP_TCGEN05_CTA_BUDGET, device_sms, launch, supports_tcgen05_sm10x, warps,
};

/// Self-authored Blackwell `sm_100a` CUDA C++ / `tcgen05` MXFP4 MoE cubins.
const MOE_SM100: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("moe_sm100_build.py", "moe_sm100_build.py"),
        hlse::kernel_file!("moe_sm100.cu", "moe_sm100.cu"),
        hlse::kernel_file!("device_state.cuh", "device_state.cuh"),
    ],
    module: "moe_sm100_build",
};

/// Standalone 1D-TMA [`ExpertDownAccum`] and [`CombineRoutes`] module (`mode = 0` and `1` of its
/// call), kept separate from [`MOE_SM100`] so a change of one compiles the other's module again
/// neither.
const MOE_DN_SM100: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("moe_dn_sm100_build.py", "moe_dn_sm100_build.py"),
        hlse::kernel_file!("moe_dn_sm100.cu", "moe_dn_sm100.cu"),
        hlse::kernel_file!("device_state.cuh", "device_state.cuh"),
    ],
    module: "moe_dn_sm100_build",
};

/// Standalone zero-VRAM `SharedUpSwigluQuant` module (`0 B` static SMEM, warp-coalesced `w_scale`
/// preload, and optional 1D `128x4 VEC32_UE8M0` pre-swizzled `h_scales` output), kept separate
/// from [`MOE_SM100`] so `expert_up_native`'s packed-scale cache stays untouched across hot
/// updates.
const MOE_SHARED_UP_SM100: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!(
            "moe_shared_up_sm100_build.py",
            "moe_shared_up_sm100_build.py"
        ),
        hlse::kernel_file!("moe_shared_up_sm100.cu", "moe_shared_up_sm100.cu"),
        hlse::kernel_file!("device_state.cuh", "device_state.cuh"),
    ],
    module: "moe_shared_up_sm100_build",
};

/// The low-batch routed-expert chain adapted from sgl-nvidia-mega (route kernel, GEMM1 and the
/// pipelined GEMM2 at 96 registers) and its host launcher ([`RoutedExperts`]).
const ROUTED_MOE: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("routed_moe_build.py", "routed_moe_build.py"),
        hlse::kernel_file!("routed_moe_sm100.cu", "routed_moe_sm100.cu"),
        hlse::kernel_file!("device_state.cuh", "device_state.cuh"),
        hlse::kernel_file!("routed_route.cuh", "routed_route.cuh"),
        hlse::kernel_file!("routed_route.cu", "routed_route.cu"),
        hlse::kernel_file!("routed_route_wide.cu", "routed_route_wide.cu"),
        hlse::kernel_file!("routed_gemm1.cu", "routed_gemm1.cu"),
        hlse::kernel_file!("routed_gemm2_pipe.cu", "routed_gemm2_pipe.cu"),
    ],
    module: "routed_moe_build",
};

/// Blackwell `sm_100a` zero-SMEM PDL helpers for `TEP` and `DEP` (`ExpertUnion`) MoE routing,
/// slot permutation, masked local-shard combine, and post-combine shared-expert addition.
const MOE_EXCHANGE_SM100: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("moe_exchange_build.py", "moe_exchange_build.py"),
        hlse::kernel_file!("moe_exchange_sm100.cu", "moe_exchange_sm100.cu"),
    ],
    module: "moe_exchange_build",
};

/// Compiles and launches one cubin from [`MOE_SM100`] over `grid`.
fn launch_moe_cuda(
    constants: &[Constant],
    grid: [usize; 3],
    arguments: &mut [Arg<'_>],
) -> Result<()> {
    let module = compute::module(MOE_SM100, constants)?;
    compute::launch(&module, Grid { blocks: grid }, arguments)
}

/// Whether the self-authored Blackwell `sm_100a` `tcgen05` MoE kernels serve this expert layout.
pub fn supports_sm100_moe(held: usize, hidden: usize, intermediate: usize, tile: usize) -> bool {
    supports_tcgen05_sm10x().unwrap_or(false)
        && held <= 512
        && hidden.is_multiple_of(256)
        && intermediate >= 128
        && intermediate.is_multiple_of(64)
        && matches!(tile, SMALL_TILE | LARGE_TILE | XLARGE_TILE)
}

/// Fixed K-depth contract of `moe_dn_sm100.cu` (`512`-element main TMA box + `64`-element tail
/// TMA box = `288`-byte FP4 row stride).
const EXPERT_DOWN_ACCUM_DEPTH: usize = 576;

/// Whether the native Blackwell `ExpertDownAccum` kernel (`moe_dn_sm100.cu`) serves this expert
/// layout and tile shape.
pub fn supports_down_accum(
    held: usize,
    hidden: usize,
    intermediate: usize,
    top: usize,
    tile: usize,
) -> bool {
    tile == SMALL_TILE
        && intermediate == EXPERT_DOWN_ACCUM_DEPTH
        && matches!(top, 3 | 6)
        && supports_sm100_moe(held, hidden, intermediate, tile)
}

operator! {
    /// Each token's experts and their weights from its router logits `logits` `[tokens,
    /// experts]` FP32: the `top` largest `sqrt(softplus(logit)) + bias`, each weight its
    /// expert's score over the chosen scores' sum, times `scale`. `out` `[tokens, 2 · top]`
    /// I32: the experts, then the weights' FP32 bits.
    Route, RouteArgs = "route" {
        logits: read,
        bias: read,
        scale: float,
        out: write,
    }
}

struct RouteKernel;

impl Kernel<Route> for RouteKernel {
    fn launch(&self, a: RouteArgs<'_>) -> Result<()> {
        let (tokens, experts, top) = (a.logits.len(), a.logits.width(), a.out.width() / 2);
        if tokens == 0 {
            return Ok(());
        }

        launch(
            "route",
            vec![
                Param::Read("logits_ptr", a.logits),
                Param::Read("bias_ptr", a.bias),
                Param::Write("out_ptr", a.out),
                Param::Float("scale", a.scale),
            ],
            &[
                ("EXPERTS", Value::from(experts)),
                ("PADDED", Value::from(experts.next_power_of_two())),
                ("TOP", Value::from(top)),
                ("LANES", Value::from(top.next_power_of_two())),
                ("PDL", Value::Bool(true)),
                warps(4),
            ],
            [tokens, 1, 1],
        )
    }
}

/// Grouped-GEMM M-tile heights derived from average routes per held expert: `16` up to `16`
/// routes/expert (decode/verify), `32` below `32` routes/expert, and `64` once average
/// routes/expert reaches a full 32-row tile (2K/4K+ prefills, matching the 2-CTA/SM `N_TILE=64`
/// `BM=64` `tcgen05` kernel's double-buffered TMEM and L2-shared `g_codes` footprint).
const SMALL_TILE: usize = 16;
const LARGE_TILE: usize = 32;
const XLARGE_TILE: usize = 64;

/// The routes of `routes` routes to `held` experts grouped by expert, each expert's run padded
/// to whole tiles of `tile` slots: [`Align`]'s output, `held` I32 of scratch, the slots' routes
/// and the tiles' experts.
#[derive(Clone, Copy, Debug)]
pub struct Grouping {
    pub held: usize,
    pub capacity: usize,
    pub tiles: usize,
    /// The slots of a tile: the rows of a grouped product's tile, sixteen when average routes per
    /// held expert do not exceed sixteen and thirty-two above that.
    pub tile: usize,
}

impl Grouping {
    pub fn with_tile(routes: usize, held: usize, tile: usize) -> Self {
        let active = routes.min(held);
        let tiles = match routes {
            0 => 0,
            _ => active + (routes - active) / tile,
        };
        let capacity = tiles * tile;

        Self {
            held,
            capacity,
            tiles,
            tile,
        }
    }

    pub fn new(routes: usize, held: usize) -> Self {
        let tile = if routes <= held.saturating_mul(SMALL_TILE) {
            SMALL_TILE
        } else if routes < held.saturating_mul(LARGE_TILE) {
            LARGE_TILE
        } else {
            XLARGE_TILE
        };
        Self::with_tile(routes, held, tile)
    }

    /// Chooses the tile height using expected local routes (`ceil(routes / shards)`) so sharded
    /// `DEP` unions keep `SMALL_TILE = 16` at decode/verify batch sizes and cap at `LARGE_TILE =
    /// 32` for larger exchange capacities (keeping fused `launch_align_dispatched` active and
    /// avoiding `XLARGE_TILE = 64` zero-padding inflation when `received` is an over-provisioned
    /// exchange buffer or whole-expert `DEP` slices already divide `128` evenly), while still
    /// sizing `tiles` and `capacity` for all `routes` in the worst-case skew.
    pub fn for_sharded(routes: usize, held: usize, shards: usize) -> Self {
        let expected_local = routes.div_ceil(shards.max(1));
        let tile = if expected_local <= held.saturating_mul(SMALL_TILE) {
            SMALL_TILE
        } else {
            LARGE_TILE
        };
        Self::with_tile(routes, held, tile)
    }

    /// Reconstructs the `Grouping` matching an already-allocated `aligned` tensor length
    /// (`Grouping::elements`) so `Align`, `ExpertUp`, and `ExpertDown` always agree on `tile`.
    pub fn from_aligned(aligned_len: usize, routes: usize, held: usize) -> Self {
        for tile in [SMALL_TILE, LARGE_TILE, XLARGE_TILE] {
            let candidate = Self::with_tile(routes, held, tile);
            if aligned_len == candidate.elements() {
                return candidate;
            }
        }
        Self::with_tile(routes, held, XLARGE_TILE)
    }

    /// The I32 elements of [`Align`]'s output.
    pub fn elements(&self) -> usize {
        self.held + self.capacity + self.tiles
    }
}

operator! {
    /// The routes `routes` ([`Route`]'s output) to the `held` experts from `first` on, grouped
    /// by expert in tiles of [`Grouping::tile`] slots: `out` I32 of [`Grouping::elements`], the
    /// program's scratch, each slot's route (`-1` for padding), each tile's held expert (`-1`
    /// past the last).
    Align, AlignArgs = "align_det_sm100" {
        routes: read,
        first: integer,
        held: integer,
        out: write,
    }
}

struct AlignKernel;

impl Kernel<Align> for AlignKernel {
    fn launch(&self, a: AlignArgs<'_>) -> Result<()> {
        let (tokens, top) = (a.routes.len(), a.routes.width() / 2);
        let routes = tokens * top;
        if routes == 0 {
            return Ok(());
        }
        let grouping = Grouping::from_aligned(a.out.len(), routes, a.held);
        if supports_tcgen05_sm10x()?
            && a.held <= 512
            && matches!(grouping.tile, SMALL_TILE | LARGE_TILE | XLARGE_TILE)
        {
            return launch_moe_cuda(
                &[
                    ("kernel", Value::Text("align_sm100")),
                    ("top", Value::from(top)),
                    ("block_m", Value::from(grouping.tile)),
                ],
                [1, 1, 1],
                &mut [
                    Arg::Read(a.routes),
                    Arg::Write(a.out),
                    Arg::from(routes),
                    Arg::from(grouping.capacity),
                    Arg::from(grouping.tiles),
                    Arg::from(a.first),
                    Arg::from(a.held),
                ],
            );
        }

        // Portable Triton align block size: one 1024-route pass when routes fit, or 2048-route
        // streaming chunks for larger prefills.
        const ALIGN_SMALL_CHUNK: usize = 1024;
        const ALIGN_LARGE_CHUNK: usize = 2048;
        let chunk = if routes > ALIGN_SMALL_CHUNK {
            ALIGN_LARGE_CHUNK
        } else {
            ALIGN_SMALL_CHUNK
        };

        launch(
            "align",
            vec![
                Param::Read("routes_ptr", a.routes),
                Param::Write("out_ptr", a.out),
                Param::Int("routes", routes),
                Param::Int("capacity", grouping.capacity),
                Param::Int("block_count", grouping.tiles),
                Param::Int("first", a.first),
                Param::Int("held", a.held),
            ],
            &[
                ("HELD", Value::from(a.held.next_power_of_two())),
                ("TOP", Value::from(top)),
                ("BLOCK_M", Value::from(grouping.tile)),
                ("CHUNK", Value::from(chunk)),
                warps(8),
                ("num_stages", Value::Integer(1)),
            ],
            [1, 1, 1],
        )
    }
}

operator! {
    /// The first expert product of every route and its fused gated activation + E4M3 quantization:
    /// reads pre-quantized `(codes, scales)` `[tokens, depth]`, computes `up_gate` FP4 products,
    /// applies bounded weighted SwiGLU and writes quantized `(h_codes, h_scales)` `[capacity,
    /// width]` directly for [`ExpertDown`]. `scale` holds `up_gate`'s UE8M0 scales, `[held, 2 ·
    /// width, depth / 32]` in its row order or, for the native `sm_100a` kernel only, as its
    /// `[held, tiles, depth / 128, 512]` slabs (`moe::up_gate_scales`). `work_ctr` is either the
    /// `[64]` U32 counter buffer already zeroed by [`RouterOverlap`] (enabling dynamic
    /// work-stealing on `counters[32]` in the packed `N_TILE = 64` decode kernels) or a 1-element
    /// sentinel (selecting static scheduling).
    ExpertUp, ExpertUpArgs = "expert_up" {
        codes: read,
        scales: read,
        aligned: read,
        routes: read,
        up_gate: read,
        scale: read,
        limit: float,
        h_codes: write,
        h_scales: write,
        work_ctr: write,
    }
}

/// The weight rows and depth channels of one program of `expert_gemm`.
const EXPERT_COLUMNS: usize = 128;
const EXPERT_DEPTH: usize = 256;

/// The channels of a slot one program of `expert_act_quant` computes.
const ACT_CHANNELS: usize = 256;

/// The arguments of one launch of `expert_gemm`.
struct ExpertGemm<'a> {
    codes: &'a Tensor,
    scales: &'a Tensor,
    aligned: &'a Tensor,
    grouping: Grouping,
    weight: &'a Tensor,
    scale: &'a Tensor,
    out: &'a mut Tensor,
    top: usize,
    by_token: bool,
    block_n: usize,
    stages: i64,
    swap_grid: bool,
}

/// Launches `expert_gemm` over every column tile of the stacks' rows and every route tile.
fn expert_gemm(a: ExpertGemm<'_>) -> Result<()> {
    let (width, depth) = (a.weight.shape()[1], a.weight.shape()[2] * 2);
    if width % a.block_n != 0 || depth % EXPERT_DEPTH != 0 {
        return Err(Error::new(format!(
            "expert stacks of {:?}: no whole tiles of {} rows and {EXPERT_DEPTH} channels",
            a.weight.shape(),
            a.block_n
        )));
    }
    let cols = width / a.block_n;
    let grid = match a.swap_grid {
        true => [a.grouping.tiles, cols, 1],
        false => [cols, a.grouping.tiles, 1],
    };

    launch(
        "expert_gemm",
        vec![
            Param::Read("codes_ptr", a.codes),
            Param::Read("scales_ptr", a.scales),
            Param::Read("aligned_ptr", a.aligned),
            Param::Read("w_ptr", a.weight),
            Param::Read("s_ptr", a.scale),
            Param::Write("out_ptr", a.out),
            Param::Int("width", width),
            Param::Int("depth", depth),
            Param::Int("held", a.grouping.held),
            Param::Int("capacity", a.grouping.capacity),
        ],
        &[
            ("TOP", Value::from(a.top)),
            ("BY_TOKEN", Value::Bool(a.by_token)),
            ("BLOCK_M", Value::from(a.grouping.tile)),
            ("BLOCK_N", Value::from(a.block_n)),
            ("BLOCK_K", Value::from(EXPERT_DEPTH)),
            ("SWAP_GRID", Value::Bool(a.swap_grid)),
            warps(4),
            ("num_stages", Value::Integer(a.stages)),
        ],
        grid,
    )
}

/// Launches the Blackwell `sm_100a` native `tcgen05` `ExpertUp` library (`cuda.native`,
/// host-encoded `__grid_constant__ CUtensorMap`). Its weight scales `ws` are either the
/// checkpoint's rows `[held, 2 · width, depth / 32]`, read per row, or the 512-byte slabs
/// `[held, width / 64, depth / 128, 512]` the model's load arranged (`moe::up_gate_scales`), each
/// the 64 gate rows and the matching 64 up rows of 64 output columns, which one thread copies per
/// k-slab with a 1D TMA; the rank of `ws` states which, and the module is built for that layout
/// (`packed_scales`). With packed scales:
/// - Modes 0 and 1 (`tile == 16`, `tokens * depth <= 4 MiB`): the 7-warp fused `N_TILE = 64`
///   kernel at 3 CTAs/SM (`MaxShared` carveout), one tile per 64 output columns; up to 32 tokens
///   the depth is split by 8, 4 or 2 exactly as the 128-column kernels split it (so the outputs
///   keep their bits), plus the SwiGLU-quant reduce.
/// - Mode 2 (`tokens * depth > 4 MiB` or prefill `tile == 32`): fused host launch of
///   `gather_a_sm100` + 6-warp persistent `expert_up_sm100` over 128-column tiles (and a
///   64-column tail), each full tile the two fused slabs of its columns in its two MMAs.
///
/// With checkpoint-order scales, mode 1 (`tokens <= 32`) splits the depth by 8, 4 or 2 over
/// 128-column tiles, and modes 0 and 2 run the 128-column kernels at 2 CTAs/SM.
fn launch_sm100_expert_up(a: ExpertUpArgs<'_>, grouping: Grouping, top: usize) -> Result<()> {
    let ExpertUpArgs {
        codes,
        scales,
        aligned,
        routes,
        up_gate,
        scale: ws_raw,
        limit,
        h_codes,
        h_scales,
        work_ctr,
    } = a;
    let tokens = codes.len();
    let width = h_codes.width();
    let depth = codes.width();
    let held = up_gate.len();
    let packed = ws_raw.shape().len() == 4;
    // Output-column tiles per live block of the decode kernels (modes 0 and 1), which set the
    // depth split and their grid: with the load's packed scales the fused 64-column tiles (64
    // gate rows and the matching 64 up rows in one 128-row MMA), else 128-column tiles and a
    // 64-column tail. Mode 2 always runs 128-column tiles (`wide_tiles`).
    let decode_tiles = if packed {
        width / 64
    } else {
        width.div_ceil(128)
    };
    let wide_tiles = width.div_ceil(128);
    let sms = device_sms()?;
    let max_ctas = if grouping.tile == XLARGE_TILE && packed {
        2 * sms
    } else if grouping.tile >= LARGE_TILE {
        sms
    } else if tokens > SHARED_OVERLAP_TCGEN05_BM && tokens <= 4 * SHARED_OVERLAP_TCGEN05_BM {
        // Reserve `SHARED_OVERLAP_TCGEN05_CTA_BUDGET` Wave-1 CTA slots for concurrent `tcgen05`
        // `SharedOverlap` (`Up+Down` up to 2 M-tiles and `Down`-only up to 4 M-tiles) so
        // `ExpertUp` (3 CTAs/SM) and `SharedOverlap` co-schedule without overflowing TMEM.
        (3 * sms)
            .saturating_sub(SHARED_OVERLAP_TCGEN05_CTA_BUDGET)
            .max(sms)
    } else {
        3 * sms
    };
    let base_ctas = grouping.tiles * decode_tiles;
    let limit_bits = i64::from(limit.to_bits());
    let module = compute::module(
        MOE_SM100,
        &[
            ("kernel", Value::Text("expert_up_native")),
            ("top", Value::from(top)),
            ("packed_scales", Value::Bool(packed)),
        ],
    )?;

    // The depth split, the same for the fused 64-column and the 128-column kernels: it decides how
    // the partial sums over the depth associate, so keeping the 128-column kernels' choice (made
    // on their tile count) keeps every output bit; the fused kernel's grid covers its own tiles.
    let split_k = select_expert_up_split_k(grouping, width, depth, max_ctas, sms);

    let has_work_ctr = packed && work_ctr.dtype() == DType::U32 && work_ctr.len() >= 64;

    if split_k > 1 {
        let grid_blocks = (base_ctas * split_k).clamp(1, max_ctas);
        let mut part = Tensor::temporary(&[split_k, grouping.capacity, 2 * width], DType::F32);
        let mut args = [
            Arg::Read(codes),
            Arg::Read(scales),
            Arg::Read(aligned),
            Arg::Read(routes),
            Arg::Read(up_gate),
            Arg::Read(ws_raw),
            Arg::Write(h_codes),
            Arg::Write(h_scales),
            Arg::Write(&mut part),
            if has_work_ctr {
                Arg::Write(work_ctr)
            } else {
                Arg::from(0i64)
            },
            Arg::from(width),
            Arg::from(depth),
            Arg::from(limit_bits),
            Arg::from(held),
            Arg::from(grouping.capacity),
            Arg::from(grouping.tiles),
            Arg::from(grouping.tile),
            Arg::from(split_k),
            Arg::from(grid_blocks),
            Arg::from(1i64),
        ];
        return compute::launch(&module, Grid::linear(1), &mut args);
    }

    if grouping.tile == 16 && tokens * depth <= 8 * 1024 * 1024 {
        let grid_blocks = base_ctas.clamp(1, max_ctas);
        let mut args = [
            Arg::Read(codes),
            Arg::Read(scales),
            Arg::Read(aligned),
            Arg::Read(routes),
            Arg::Read(up_gate),
            Arg::Read(ws_raw),
            Arg::Write(h_codes),
            Arg::Write(h_scales),
            Arg::from(0i64),
            if has_work_ctr {
                Arg::Write(work_ctr)
            } else {
                Arg::from(0i64)
            },
            Arg::from(width),
            Arg::from(depth),
            Arg::from(limit_bits),
            Arg::from(held),
            Arg::from(grouping.capacity),
            Arg::from(grouping.tiles),
            Arg::from(grouping.tile),
            Arg::from(1i64),
            Arg::from(grid_blocks),
            Arg::from(0i64),
        ];
        return compute::launch(&module, Grid::linear(1), &mut args);
    }

    let mode2_tiles = if packed && grouping.tile == XLARGE_TILE {
        width / 64
    } else {
        wide_tiles
    };
    let grid_blocks = (grouping.tiles * mode2_tiles).clamp(1, max_ctas);
    let mut g_codes = Tensor::temporary(&[grouping.capacity, depth], DType::Fp8);
    let mut g_scales = Tensor::temporary(&[grouping.capacity, depth / 32], DType::E8m0);
    let mut args = [
        Arg::Read(codes),
        Arg::Read(scales),
        Arg::Read(aligned),
        Arg::Read(routes),
        Arg::Read(up_gate),
        Arg::Read(ws_raw),
        Arg::Write(h_codes),
        Arg::Write(h_scales),
        Arg::Write(&mut g_codes),
        Arg::Write(&mut g_scales),
        Arg::from(width),
        Arg::from(depth),
        Arg::from(limit_bits),
        Arg::from(held),
        Arg::from(grouping.capacity),
        Arg::from(grouping.tiles),
        Arg::from(grouping.tile),
        Arg::from(1i64),
        Arg::from(grid_blocks),
        Arg::from(2i64),
    ];
    compute::launch(&module, Grid::linear(1), &mut args)
}

/// Split-K factor for native `sm_100a` `ExpertUp`: when `SMALL_TILE` total 128-column tiles
/// (`base_ctas_128`) are not already saturating the device with multi-wave work
/// (`grouping.tiles <= 2 * sms && base_ctas_128 <= 10 * sms`), K-splitting eliminates wave-tail
/// idle time while live partial writes stay L2-resident (empty padding slots are skipped), picking
/// `8` while `base_ctas_128 * 8 <= max_ctas`, else `4` or `2` when `depth / 128` divides evenly.
/// Wide whole-expert slices (`width = 2304`, 18 128-column tiles/expert) already generate
/// multi-wave CTA grids at mid/high batch and stay at `split_k = 1` (`mode = 0`, single fused
/// kernel, zero FP32 partial round-trips).
pub(crate) const fn select_expert_up_split_k(
    grouping: Grouping,
    width: usize,
    depth: usize,
    max_ctas: usize,
    sms: usize,
) -> usize {
    let k_slabs = depth / 128;
    let base_ctas_128 = grouping.tiles * width.div_ceil(128);
    if grouping.tile == SMALL_TILE
        && grouping.tiles <= 2 * sms
        && base_ctas_128 <= 10 * sms
        && k_slabs >= 2
    {
        if base_ctas_128 * 8 <= max_ctas && k_slabs.is_multiple_of(8) {
            8
        } else if k_slabs.is_multiple_of(4) {
            4
        } else if k_slabs.is_multiple_of(2) {
            2
        } else {
            1
        }
    } else {
        1
    }
}

/// Co-resident CTA capacity of `launch_sm100_expert_down` on `sms` multiprocessors
/// (`1 CTA/SM` for `tile >= 32`, `2 CTAs/SM` for `tile == 16`).
pub(crate) const fn expert_down_max_ctas(grouping: Grouping, sms: usize) -> usize {
    if grouping.tile >= LARGE_TILE {
        sms
    } else {
        2 * sms
    }
}

/// Whether the auxiliary `ffn_spread` should join before `ExpertDown` rather than overlapping it:
/// true while `grouping.tiles` fits inside `ExpertDown`'s co-resident CTA capacity
/// (`expert_down_max_ctas`), keeping `ExpertDown -> SharedOverlapCombine` back-to-back on the
/// trailing PDL chain; above that, `ExpertDown` sweeps multiple M-tiles per CTA and hides the
/// spread.
pub(crate) const fn expert_down_joins_before(grouping: Grouping, sms: usize) -> bool {
    grouping.tiles <= expert_down_max_ctas(grouping, sms)
}

/// Launches the Blackwell `sm_100a` native `tcgen05` `ExpertDown` library (`N=256`, raw `ws_raw`
/// scales, host-encoded `__grid_constant__ CUtensorMap`, zero `tmap_ws` workspace).
fn launch_sm100_expert_down(
    h_codes: &Tensor,
    h_scales: &Tensor,
    aligned: &Tensor,
    down: &Tensor,
    ws_raw: &Tensor,
    out: &mut Tensor,
    grouping: Grouping,
) -> Result<()> {
    let (width, depth) = (out.width(), h_codes.width());
    let held = down.len();
    let sms = device_sms()?;
    let max_ctas = expert_down_max_ctas(grouping, sms);
    let grid_blocks = (grouping.tiles * (width / 256)).clamp(1, max_ctas);
    let mode = if out.dtype() == DType::F32 {
        3i64
    } else {
        0i64
    };
    let module = compute::module(MOE_SM100, &[("kernel", Value::Text("expert_dn_native"))])?;
    let mut args = [
        Arg::Read(h_codes),
        Arg::Read(h_scales),
        Arg::Read(aligned),
        Arg::Read(down),
        Arg::Read(ws_raw),
        Arg::from(0i64),
        Arg::Write(out),
        Arg::from(width),
        Arg::from(depth),
        Arg::from(held),
        Arg::from(grouping.capacity),
        Arg::from(grouping.tiles),
        Arg::from(grouping.tile),
        Arg::from(grid_blocks),
        Arg::from(0i64),
        Arg::from(0i64),
        Arg::from(mode),
    ];
    compute::launch(&module, Grid::linear(1), &mut args)
}

operator! {
    /// The routed experts of up to [`ROUTED_MAX_TOKENS`] tokens in 8-row tiles, as
    /// sgl-nvidia-mega's low-batch chain computes them: a route kernel groups `routes`' slots
    /// (from expert `first` on) by expert into 8-row tiles; GEMM1 computes each tile's
    /// `x · w13ᵀ` from the MXFP8 `(codes, scales)` `[tokens, depth]` and FP4 `up_gate` (with
    /// `up_scale` as `moe::up_gate_scales` packs it) and quantizes the clamped SwiGLU (`limit`) to
    /// MXFP8; GEMM2 computes `h · downᵀ` (`down_scale` in the checkpoint's row order) and stores
    /// each route's `w · bf16(row)` (its weight from `routes`) as FP32 into `out` `[tokens · top,
    /// width]` (route `token · top + k`), which [`RoutedSum`](crate::hyper::RoutedSum) adds onto
    /// the shared expert's output in route order. A bound `record` is the route record the
    /// router already wrote ([`RouterOverlap`](super::RouterOverlap) phase 7, at most
    /// [`ROUTER_RECORD_TOKENS`] tokens, [`routed_record_len`] words): the chain then launches
    /// no route kernel of its own.
    RoutedExperts, RoutedExpertsArgs = "routed_experts" {
        codes: read,
        scales: read,
        routes: read,
        record: bound,
        up_gate: read,
        up_scale: read,
        down: read,
        down_scale: read,
        first: integer,
        limit: float,
        out: write,
    }
}

/// The most 8-row tiles any routing of `tokens * top` slots over `held` experts makes
/// (upstream's `max_ctas`).
fn routed_ctas(tokens: usize, top: usize, held: usize) -> usize {
    let slots = tokens * top;
    let filled = slots.min(held);
    filled + (slots - filled) / 8
}

/// The I32 words of a router-built route record for [`RoutedExperts`]: the record (counts,
/// tile -> expert, tile -> row limit, padded row -> slot) followed by one slot -> row word per
/// slot (routed_route.cuh's layout).
pub fn routed_record_len(tokens: usize, top: usize, held: usize) -> usize {
    let ctas = routed_ctas(tokens, top, held);
    4 + 2 * ctas.next_multiple_of(4) + 8 * ctas + tokens * top
}

/// Whether [`RoutedExperts`] serves `tokens` tokens of this expert layout: `sm_100a`, hidden
/// 5120, a 576-wide intermediate slice, the packed up/gate scales, at most 384 held experts in
/// whole warps of 32, and at most [`ROUTED_MAX_TOKENS`] tokens of at most 8 experts each.
pub fn supports_routed_experts(
    tokens: usize,
    top: usize,
    held: usize,
    hidden: usize,
    intermediate: usize,
    packed_scales: bool,
) -> bool {
    supports_tcgen05_sm10x().unwrap_or(false)
        && (1..=ROUTED_MAX_TOKENS).contains(&tokens)
        && (1..=ROUTED_MAX_TOP).contains(&top)
        && hidden == ROUTED_HIDDEN
        && intermediate == ROUTED_SLICE
        && packed_scales
        && held.is_multiple_of(ROUTED_EXPERT_ALIGN)
        && (ROUTED_EXPERT_ALIGN..=ROUTED_MAX_EXPERTS).contains(&held)
}

struct RoutedExpertsKernel;

impl Kernel<RoutedExperts> for RoutedExpertsKernel {
    fn launch(&self, a: RoutedExpertsArgs<'_>) -> Result<()> {
        let tokens = a.codes.len();
        let top = a.routes.width() / 2;
        let held = a.up_gate.len();
        let (hidden, intermediate) = (a.codes.width(), a.down.width() * 2);
        if tokens == 0 {
            return Ok(());
        }
        let packed = a.up_scale.shape().len() == 4;
        if !supports_routed_experts(tokens, top, held, hidden, intermediate, packed) {
            return Err(Error::new(format!(
                "routed_experts: no 8-row-tile chain for {tokens} tokens of top {top} over                  {held} experts, hidden {hidden}, intermediate {intermediate}"
            )));
        }

        // The chain's scratch, sized by the most 8-row tiles any routing of the slots makes.
        let slots = tokens * top;
        let ctas = routed_ctas(tokens, top, held);
        let prebuilt = a.record.is_bound();
        if prebuilt
            && (tokens > ROUTER_RECORD_TOKENS
                || a.record.dtype() != DType::I32
                || a.record.len() != routed_record_len(tokens, top, held))
        {
            return Err(Error::new(format!(
                "routed_experts: a router-built record {:?} {} for {tokens} tokens of top {top} \
                 over {held} experts",
                a.record.shape(),
                a.record.dtype().name()
            )));
        }
        let mut record =
            Tensor::temporary(&[routed_record_len(tokens, top, held) - slots], DType::I32);
        let mut permuted = Tensor::temporary(&[slots], DType::I32);
        let mut h = Tensor::temporary(&[8 * ctas, 640], DType::Fp8);
        let mut h_scales = Tensor::temporary(&[(8 * ctas).next_multiple_of(128) * 20], DType::E8m0);

        let module = compute::module(ROUTED_MOE, &[("kernel", Value::Text("routed_experts"))])?;
        let mut args = [
            Arg::Read(a.codes),
            Arg::Read(a.scales),
            Arg::Read(a.routes),
            Arg::Read(a.up_gate),
            Arg::Read(a.up_scale),
            Arg::Read(a.down),
            Arg::Read(a.down_scale),
            // A null `permuted` tells the module the record is prebuilt.
            if prebuilt {
                Arg::Read(a.record)
            } else {
                Arg::Write(&mut record)
            },
            if prebuilt {
                Arg::from(0usize)
            } else {
                Arg::Write(&mut permuted)
            },
            Arg::Write(&mut h),
            Arg::Write(&mut h_scales),
            Arg::Write(a.out),
            Arg::from(tokens),
            Arg::from(top),
            Arg::from(held),
            Arg::from(a.first),
            Arg::from(i64::from(a.limit.to_bits())),
        ];
        compute::launch(&module, Grid::linear(1), &mut args)
    }
}

struct ExpertUpKernel;

impl Kernel<ExpertUp> for ExpertUpKernel {
    fn launch(&self, a: ExpertUpArgs<'_>) -> Result<()> {
        let (width, depth, top) = (a.h_codes.width(), a.codes.width(), a.routes.width() / 2);
        let routes = a.codes.len() * top;
        let held = a.up_gate.len();
        let grouping = Grouping::from_aligned(a.aligned.len(), routes, held);
        if a.codes.is_empty() {
            return Ok(());
        }
        if supports_sm100_moe(held, depth, width, grouping.tile) {
            return launch_sm100_expert_up(a, grouping, top);
        }

        if a.scale.shape().len() != 3 {
            return Err(Error::new(
                "the portable expert GEMM reads the up/gate scales in the checkpoint's row order, \
                 not as the native kernel's slabs",
            ));
        }
        let swap_grid = grouping.tile > SMALL_TILE;
        let mut products = Tensor::temporary(&[grouping.capacity, 2 * width], DType::Bf16);
        expert_gemm(ExpertGemm {
            codes: a.codes,
            scales: a.scales,
            aligned: a.aligned,
            grouping,
            weight: a.up_gate,
            scale: a.scale,
            out: &mut products,
            top,
            by_token: true,
            block_n: EXPERT_COLUMNS,
            stages: 1,
            swap_grid,
        })?;

        launch(
            "expert_act_quant",
            vec![
                Param::Read("x_ptr", &products),
                Param::Read("aligned_ptr", a.aligned),
                Param::Read("routes_ptr", a.routes),
                Param::Write("codes_ptr", a.h_codes),
                Param::Write("scales_ptr", a.h_scales),
                Param::Int("width", width),
                Param::Float("limit", a.limit),
                Param::Int("held", grouping.held),
                Param::Int("capacity", grouping.capacity),
            ],
            &[
                ("TOP", Value::from(top)),
                ("BLOCK_M", Value::from(grouping.tile)),
                ("BLOCK", Value::from(ACT_CHANNELS)),
                warps(4),
            ],
            [width.div_ceil(ACT_CHANNELS), grouping.tiles, 1],
        )
    }
}

operator! {
    /// The second expert product of every route: `out[route] = h[slot] · downᵀ` of the slot's
    /// expert, over pre-quantized `(h_codes, h_scales)` `[capacity, depth]` from [`ExpertUp`].
    ExpertDown, ExpertDownArgs = "expert_down" {
        h_codes: read,
        h_scales: read,
        aligned: read,
        down: read,
        scale: read,
        out: write,
    }
}

struct ExpertDownKernel;

impl Kernel<ExpertDown> for ExpertDownKernel {
    fn launch(&self, a: ExpertDownArgs<'_>) -> Result<()> {
        let routes = a.out.len();
        let held = a.down.len();
        let grouping = Grouping::from_aligned(a.aligned.len(), routes, held);
        if routes == 0 {
            return Ok(());
        }
        if supports_sm100_moe(held, a.out.width(), a.h_codes.width(), grouping.tile) {
            return launch_sm100_expert_down(
                a.h_codes, a.h_scales, a.aligned, a.down, a.scale, a.out, grouping,
            );
        }

        let swap_grid = grouping.tile > SMALL_TILE;
        expert_gemm(ExpertGemm {
            codes: a.h_codes,
            scales: a.h_scales,
            aligned: a.aligned,
            grouping,
            weight: a.down,
            scale: a.scale,
            out: a.out,
            top: 1,
            by_token: false,
            block_n: EXPERT_COLUMNS,
            stages: 1,
            swap_grid,
        })
    }
}

operator! {
    /// The routed down projection of the shared-expert accumulation path: Blackwell `tcgen05`
    /// FP4 `w2` over pre-quantized `(h_codes, h_scales)` `[capacity, depth]` from [`ExpertUp`],
    /// storing each route's FP32 row once into `routes` `[tokens * top, width]` (route
    /// `token * top + k`). Nothing is accumulated: the rows are added to the shared expert's
    /// output in route order by [`CombineRoutes`] or by the fused HC all-reduce's FP32 input
    /// load, which give the same bits, so the sum does not depend on CTA timing.
    ExpertDownAccum, ExpertDownAccumArgs = "expert_down_accum" {
        h_codes: read,
        h_scales: read,
        aligned: read,
        down: read,
        scale: read,
        top: integer,
        routes: write,
    }
}

struct ExpertDownAccumKernel;

impl Kernel<ExpertDownAccum> for ExpertDownAccumKernel {
    fn launch(&self, a: ExpertDownAccumArgs<'_>) -> Result<()> {
        let routes = a.routes.len();
        if routes == 0 {
            return Ok(());
        }
        if a.top == 0 || !routes.is_multiple_of(a.top) {
            return Err(Error::new(format!(
                "expert_down_accum: {routes} route rows are no whole tokens of top {}",
                a.top
            )));
        }
        let (width, depth) = (a.routes.width(), a.h_codes.width());
        let tokens = routes / a.top;
        let held = a.down.len();
        let grouping = Grouping::new(routes, held);
        let sms = device_sms()?;
        let grid_blocks = (grouping.tiles * (width / 128)).clamp(1, 3 * sms);
        let module = compute::module(
            MOE_DN_SM100,
            &[("kernel", Value::Text("expert_dn_accum_native"))],
        )?;
        let mut args = [
            Arg::Read(a.h_codes),
            Arg::Read(a.h_scales),
            Arg::Read(a.aligned),
            Arg::Read(a.down),
            Arg::Read(a.scale),
            Arg::from(0usize),
            Arg::from(0usize),
            Arg::Write(a.routes),
            Arg::from(width),
            Arg::from(depth),
            Arg::from(held),
            Arg::from(grouping.capacity),
            Arg::from(grouping.tiles),
            Arg::from(grouping.tile),
            Arg::from(grid_blocks),
            Arg::from(a.top),
            Arg::from(tokens),
            Arg::from(0usize),
        ];
        compute::launch(&module, Grid::linear(1), &mut args)
    }
}

operator! {
    /// The route-order combine of [`ExpertDownAccum`]'s rows: `out[t] = bf16(accum[t] +
    /// routes[t · top + 0] + … + routes[t · top + top − 1])`, FP32 adds rounded to nearest in
    /// exactly this order, then one round-to-nearest-even to BF16. `accum` `[tokens, width]` FP32
    /// holds the shared expert's output and `routes` `[tokens · top, width]` FP32 the routed rows;
    /// `out` is `[tokens, width]` BF16. The fused HC all-reduce computes the same bits from the
    /// same operands (`ld_f32x8_as_bf16_u4` in `hc_allreduce_lamport_sm100.cu`).
    CombineRoutes, CombineRoutesArgs = "combine_routes" {
        accum: read,
        routes: read,
        top: integer,
        out: write,
    }
}

struct CombineRoutesKernel;

impl Kernel<CombineRoutes> for CombineRoutesKernel {
    fn launch(&self, a: CombineRoutesArgs<'_>) -> Result<()> {
        let (tokens, width) = (a.accum.len(), a.accum.width());
        if tokens == 0 {
            return Ok(());
        }
        if a.top == 0
            || a.accum.dtype() != DType::F32
            || a.routes.dtype() != DType::F32
            || a.routes.len() != tokens * a.top
            || a.routes.width() != width
            || a.out.dtype() != DType::Bf16
            || a.out.len() != tokens
            || a.out.width() != width
        {
            return Err(Error::new(format!(
                "combine_routes: accum {:?} {}, routes {:?} {} over top {}, out {:?} {}",
                a.accum.shape(),
                a.accum.dtype().name(),
                a.routes.shape(),
                a.routes.dtype().name(),
                a.top,
                a.out.shape(),
                a.out.dtype().name(),
            )));
        }
        let module = compute::module(
            MOE_DN_SM100,
            &[("kernel", Value::Text("expert_dn_accum_native"))],
        )?;
        // The module's call with only the combine's operands set (`mode = 1`).
        let mut args = [
            Arg::from(0usize),
            Arg::from(0usize),
            Arg::from(0usize),
            Arg::from(0usize),
            Arg::from(0usize),
            Arg::Read(a.accum),
            Arg::Write(a.out),
            Arg::Read(a.routes),
            Arg::from(width),
            Arg::from(0usize),
            Arg::from(0usize),
            Arg::from(0usize),
            Arg::from(0usize),
            Arg::from(0usize),
            Arg::from(0usize),
            Arg::from(a.top),
            Arg::from(tokens),
            Arg::from(1usize),
        ];
        compute::launch(&module, Grid::linear(1), &mut args)
    }
}

operator! {
    /// Fused Blackwell `sm_100a` `tcgen05` MXFP8 shared-expert up/gate projection + bounded
    /// SwiGLU + per-32 E4M3 quantization: outputs `(h_codes, h_scales)` `[rows, inter]`.
    SharedUpSwigluQuant, SharedUpSwigluQuantArgs = "shared_up_swiglu_quant_sm100" {
        codes: read,
        scales: read,
        weight: read,
        w_scale: read,
        limit: float,
        h_codes: write,
        h_scales: write,
    }
}

struct SharedUpSwigluQuantKernel;

/// Maximum rows routed through single-kernel fused `cluster=(1,1,4)` / `cluster=(1,1,2)` DSMEM
/// split-K `SharedUpSwigluQuant` (covers 4-token verify batches up to c80 = 320 tokens whenever
/// the cluster grid fits a single wave on the device's multiprocessors).
pub(crate) const SHARED_UP_DSMEM_MAX_ROWS: usize = 320;

impl Kernel<SharedUpSwigluQuant> for SharedUpSwigluQuantKernel {
    fn launch(&self, a: SharedUpSwigluQuantArgs<'_>) -> Result<()> {
        let rows = a.codes.len();
        if rows == 0 {
            return Ok(());
        }
        let depth = a.codes.width();
        let inter = a.h_codes.width();
        let swizzle_scales = a.h_scales.shape().len() == 1;
        if swizzle_scales {
            let expected = rows.next_multiple_of(128) * (inter / 32).next_multiple_of(4);
            if a.h_scales.len() != expected || a.h_scales.dtype() != DType::E8m0 {
                return Err(Error::new(format!(
                    "shared_up_swiglu_quant_sm100: 1D swizzled h_scales shape {:?} ({}), expected [{expected}] (e8m0)",
                    a.h_scales.shape(),
                    a.h_scales.dtype().name(),
                )));
            }
        }
        let n_tiles = inter / 64;
        let sms = device_sms()?;
        let max_ctas = 3 * sms;

        // Match `bm` to row count (avoiding wasted padding at `rows <= 16`, using `bm = 64`
        // for `65..=128`, and using `bm = 128` for `129..=SHARED_UP_DSMEM_MAX_ROWS` when
        // `cluster=(1,1,4)` DSMEM split-K=4 fits in a single wave on the device's multiprocessors).
        let bm = if rows <= 8 {
            8
        } else if rows <= 16 {
            16
        } else if rows <= 64 {
            32
        } else if rows <= 128 {
            64
        } else if rows <= SHARED_UP_DSMEM_MAX_ROWS
            && depth >= 512
            && depth.is_multiple_of(512)
            && n_tiles * rows.div_ceil(128) * 4 <= sms
        {
            128
        } else {
            64
        };
        let tiles_m = rows.div_ceil(bm);
        let base_ctas = n_tiles * tiles_m;
        let limit_bits = i64::from(a.limit.to_bits());
        let swizzle_flag = i64::from(swizzle_scales);
        let module = compute::module(
            MOE_SHARED_UP_SM100,
            &[("kernel", Value::Text("shared_up_native"))],
        )?;

        if base_ctas < sms && depth >= 256 {
            let target_splits = (sms / base_ctas).clamp(2, 8);
            let chunk_k = (depth / 128).div_ceil(target_splits) * 128;
            let splits = depth.div_ceil(chunk_k);
            let grid_blocks = (base_ctas * splits).clamp(1, max_ctas);
            let mut part = Tensor::temporary(&[splits, rows, 2 * inter], DType::F32);
            let mut args = [
                Arg::Read(a.codes),
                Arg::Read(a.scales),
                Arg::Read(a.weight),
                Arg::Read(a.w_scale),
                Arg::Write(a.h_codes),
                Arg::Write(a.h_scales),
                Arg::Write(&mut part),
                Arg::from(rows),
                Arg::from(inter),
                Arg::from(depth),
                Arg::from(limit_bits),
                Arg::from(splits),
                Arg::from(chunk_k),
                Arg::from(bm),
                Arg::from(grid_blocks),
                Arg::from(swizzle_flag),
            ];
            return compute::launch(&module, Grid::linear(1), &mut args);
        }

        let grid_blocks = base_ctas.clamp(1, max_ctas);
        let mut args = [
            Arg::Read(a.codes),
            Arg::Read(a.scales),
            Arg::Read(a.weight),
            Arg::Read(a.w_scale),
            Arg::Write(a.h_codes),
            Arg::Write(a.h_scales),
            Arg::from(0i64),
            Arg::from(rows),
            Arg::from(inter),
            Arg::from(depth),
            Arg::from(limit_bits),
            Arg::from(1i64),
            Arg::from(depth),
            Arg::from(bm),
            Arg::from(grid_blocks),
            Arg::from(swizzle_flag),
        ];
        compute::launch(&module, Grid::linear(1), &mut args)
    }
}

operator! {
    /// Fused Blackwell `sm_100a` `tcgen05` MXFP8 shared-expert down projection + routed expert
    /// product sum in FP32 -> BF16 `[rows, width]`, replacing `shared_down` + `Combine`.
    SharedDownCombine, SharedDownCombineArgs = "shared_down_combine_sm100" {
        h_codes: read,
        h_scales: read,
        weight: read,
        w_scale: read,
        products: read,
        top: integer,
        out: write,
    }
}

struct SharedDownCombineKernel;

impl Kernel<SharedDownCombine> for SharedDownCombineKernel {
    fn launch(&self, a: SharedDownCombineArgs<'_>) -> Result<()> {
        let rows = a.h_codes.len();
        if rows == 0 {
            return Ok(());
        }
        let width = a.out.width();
        let depth = a.h_codes.width();
        let bm = if rows <= 32 {
            8
        } else if rows <= 64 {
            16
        } else {
            32
        };
        let n_tiles = width / 128;
        let tiles_m = rows.div_ceil(bm);
        let grid_blocks = (n_tiles * tiles_m).clamp(1, 3 * device_sms()?);
        let module = compute::module(
            MOE_SM100,
            &[
                ("kernel", Value::Text("shared_dn_native")),
                ("top", Value::from(a.top)),
            ],
        )?;
        let mut args = [
            Arg::Read(a.h_codes),
            Arg::Read(a.h_scales),
            Arg::Read(a.weight),
            Arg::Read(a.w_scale),
            Arg::Read(a.products),
            Arg::Write(a.out),
            Arg::from(rows),
            Arg::from(width),
            Arg::from(depth),
            Arg::from(bm),
            Arg::from(grid_blocks),
        ];
        compute::launch(&module, Grid::linear(1), &mut args)
    }
}

operator! {
    /// `out[t] = (Σ_j products[t · top + j]) + shared[t]` over token `t`'s routes ([`Route`]'s
    /// output) to the `held` experts from `first` on: `[tokens, width]` in `out`'s element type
    /// (FP32 before TP all-reduce, BF16 when unreduced).
    Combine, CombineArgs = "combine" {
        products: read,
        routes: read,
        shared: read,
        first: integer,
        held: integer,
        out: write,
    }
}

struct CombineKernel;

impl Kernel<Combine> for CombineKernel {
    fn launch(&self, a: CombineArgs<'_>) -> Result<()> {
        let (tokens, width, top) = (a.out.len(), a.out.width(), a.routes.width() / 2);
        if tokens == 0 {
            return Ok(());
        }

        launch(
            "combine",
            vec![
                Param::Read("products_ptr", a.products),
                Param::Read("routes_ptr", a.routes),
                Param::Read("shared_ptr", a.shared),
                Param::Write("out_ptr", a.out),
                Param::Int("width", width),
                Param::Int("first", a.first),
                Param::Int("held", a.held),
            ],
            &[
                ("TOP", Value::from(top)),
                ("BLOCK", Value::Integer(1024)),
                warps(4),
            ],
            [tokens, width.div_ceil(1024), 1],
        )
    }
}

/// Unpacks `routes [tokens, 2*top]` I32 (applying optional `slots [experts]` U32 permutation)
/// into `ids [tokens, top]` U32 and `weights [tokens, top]` F32 for
/// `collective::dispatch(Axis::Experts, ...)`.
pub fn launch_unpack_routes(
    routes: &Tensor,
    slots: Option<&Tensor>,
    ids: &mut Tensor,
    weights: &mut Tensor,
) -> Result<()> {
    let tokens = routes.len();
    let top = ids.width();
    if tokens == 0 {
        return Ok(());
    }
    let experts = slots.map_or(0, Tensor::len);
    let module = compute::module(MOE_EXCHANGE_SM100, &[])?;
    let mut args = [
        Arg::Read(routes),
        match slots {
            Some(s) => Arg::Read(s),
            None => Arg::from(0usize),
        },
        Arg::Write(ids),
        Arg::Write(weights),
        Arg::from(0usize),
        Arg::from(0usize),
        Arg::from(0usize),
        Arg::from(0usize),
        Arg::from(0usize),
        Arg::from(0usize),
        Arg::from(tokens),
        Arg::from(0usize),
        Arg::from(top),
        Arg::from(0usize),
        Arg::from(0usize),
        Arg::from(experts),
        Arg::from(0usize),
    ];
    compute::launch(&module, Grid::linear(1), &mut args)
}

/// Packs `dispatched.{ids, weights}` respecting `live [1]` U32 into `routes [received, 2*top]`
/// I32 (writing `-1` expert ids for padding rows `>= live` so `Align` skips them), and optionally
/// zeroes `work_ctr[32]` for dynamic `ExpertUp` work stealing.
pub fn launch_pack_dispatched_routes(
    ids: &Tensor,
    weights: &Tensor,
    live: Option<&Tensor>,
    routes: &mut Tensor,
    work_ctr: Option<&mut Tensor>,
) -> Result<()> {
    let tokens = ids.len();
    let top = ids.width();
    if tokens == 0 {
        return Ok(());
    }
    let module = compute::module(MOE_EXCHANGE_SM100, &[])?;
    let mut args = [
        Arg::Write(routes),
        Arg::from(0usize),
        Arg::Read(ids),
        Arg::Read(weights),
        match live {
            Some(l) => Arg::Read(l),
            None => Arg::from(0usize),
        },
        Arg::from(0usize),
        Arg::from(0usize),
        Arg::from(0usize),
        Arg::from(0usize),
        match work_ctr {
            Some(w) => Arg::Write(w),
            None => Arg::from(0usize),
        },
        Arg::from(tokens),
        Arg::from(0usize),
        Arg::from(top),
        Arg::from(0usize),
        Arg::from(0usize),
        Arg::from(0usize),
        Arg::from(1usize),
    ];
    compute::launch(&module, Grid::linear(1), &mut args)
}

/// Fused Blackwell PDL post-dispatch pack + align kernel (`op = 8` for `tile == 16`, `op = 9` for
/// `tile == 32`): zeroes `work_ctr[32]`, packs only live rows (`tok < live`) of `(ids, weights)`
/// into `routes`, and builds `aligned` in a single global pass over live routes.
#[allow(clippy::too_many_arguments)]
pub fn launch_align_dispatched(
    ids: &Tensor,
    weights: &Tensor,
    live: Option<&Tensor>,
    routes: &mut Tensor,
    aligned: &mut Tensor,
    work_ctr: Option<&mut Tensor>,
    first: usize,
    grouping: Grouping,
) -> Result<()> {
    let tokens = ids.len();
    let top = ids.width();
    if tokens == 0 {
        return Ok(());
    }
    let op = match grouping.tile {
        SMALL_TILE => 8usize,
        LARGE_TILE => 9usize,
        t => {
            return Err(Error::new(format!(
                "align_dispatched: unsupported grouping tile {t}"
            )));
        }
    };
    let module = compute::module(MOE_EXCHANGE_SM100, &[])?;
    let mut args = [
        Arg::Write(routes),
        Arg::from(0usize),
        Arg::Read(ids),
        Arg::Read(weights),
        match live {
            Some(l) => Arg::Read(l),
            None => Arg::from(0usize),
        },
        Arg::from(0usize),
        Arg::from(0usize),
        Arg::Write(aligned),
        Arg::from(0usize),
        match work_ctr {
            Some(w) => Arg::Write(w),
            None => Arg::from(0usize),
        },
        Arg::from(tokens),
        Arg::from(grouping.capacity),
        Arg::from(top),
        Arg::from(first),
        Arg::from(grouping.held),
        Arg::from(grouping.tiles),
        Arg::from(op),
    ];
    compute::launch(&module, Grid::linear(1), &mut args)
}

/// Fused Blackwell PDL post-dispatch kernel: packs `(ids, weights)` into `routes` (writing `-1`
/// past `live`), zeroes `work_ctr[32]` for dynamic `ExpertUp`, and quantizes only live rows of
/// `hidden` BF16 into `(codes, scales)` (bit-exact with `quantize_sm100`).
#[allow(clippy::too_many_arguments)]
pub fn launch_pack_quantize_dispatched(
    ids: &Tensor,
    weights: &Tensor,
    live: Option<&Tensor>,
    hidden: &Tensor,
    routes: &mut Tensor,
    codes: &mut Tensor,
    scales: &mut Tensor,
    work_ctr: &mut Tensor,
) -> Result<()> {
    let (tokens, width) = (hidden.len(), hidden.width());
    let top = ids.width();
    if tokens == 0 {
        return Ok(());
    }
    let module = compute::module(MOE_EXCHANGE_SM100, &[])?;
    let mut args = [
        Arg::Write(routes),
        Arg::from(0usize),
        Arg::Read(ids),
        Arg::Read(weights),
        match live {
            Some(l) => Arg::Read(l),
            None => Arg::from(0usize),
        },
        Arg::Read(hidden),
        Arg::from(0usize),
        Arg::Write(codes),
        Arg::Write(scales),
        Arg::Write(work_ctr),
        Arg::from(tokens),
        Arg::from(width),
        Arg::from(top),
        Arg::from(0usize),
        Arg::from(0usize),
        Arg::from(0usize),
        Arg::from(7usize),
    ];
    compute::launch(&module, Grid::linear(1), &mut args)
}

/// Remaps `routes[:, 0..top]` in place through `slots [experts]` U32 when `expert_order`
/// permutes checkpoint expert ids.
pub fn launch_remap_routes(routes: &mut Tensor, slots: &Tensor) -> Result<()> {
    let tokens = routes.len();
    let top = routes.width() / 2;
    if tokens == 0 {
        return Ok(());
    }
    let module = compute::module(MOE_EXCHANGE_SM100, &[])?;
    let mut args = [
        Arg::Write(routes),
        Arg::Read(slots),
        Arg::from(0usize),
        Arg::from(0usize),
        Arg::from(0usize),
        Arg::from(0usize),
        Arg::from(0usize),
        Arg::from(0usize),
        Arg::from(0usize),
        Arg::from(0usize),
        Arg::from(tokens),
        Arg::from(0usize),
        Arg::from(top),
        Arg::from(0usize),
        Arg::from(0usize),
        Arg::from(slots.len()),
        Arg::from(4usize),
    ];
    compute::launch(&module, Grid::linear(1), &mut args)
}

/// Native Blackwell PDL masked combine: sums `products [tokens * top, hidden]` (FP32 or BF16)
/// in exact route order `k = 0..top-1` where `first <= routes[t, k] < first + held`, adds optional
/// FP32 `shared [tokens, hidden]`, zeroes padding rows past optional `live [1]` U32, and writes
/// `out [tokens, hidden]` (FP32 or BF16).
pub fn launch_combine_masked(
    products: &Tensor,
    routes: &Tensor,
    shared: Option<&Tensor>,
    live: Option<&Tensor>,
    first: usize,
    held: usize,
    out: &mut Tensor,
) -> Result<()> {
    let (tokens, hidden) = (out.len(), out.width());
    let top = routes.width() / 2;
    if tokens == 0 {
        return Ok(());
    }
    let op = match (products.dtype(), out.dtype()) {
        (DType::Bf16, DType::Bf16) => 2usize,
        (DType::F32, DType::F32) => 5usize,
        (DType::F32, DType::Bf16) => 6usize,
        (p, o) => {
            return Err(Error::new(format!(
                "combine_masked: unsupported dtype pair ({}, {})",
                p.name(),
                o.name()
            )));
        }
    };
    let module = compute::module(MOE_EXCHANGE_SM100, &[])?;
    let mut args = [
        Arg::Read(routes),
        Arg::from(0usize),
        Arg::from(0usize),
        Arg::from(0usize),
        match live {
            Some(l) => Arg::Read(l),
            None => Arg::from(0usize),
        },
        Arg::Read(products),
        match shared {
            Some(s) => Arg::Read(s),
            None => Arg::from(0usize),
        },
        Arg::Write(out),
        Arg::from(0usize),
        Arg::from(0usize),
        Arg::from(tokens),
        Arg::from(hidden),
        Arg::from(top),
        Arg::from(first),
        Arg::from(held),
        Arg::from(0usize),
        Arg::from(op),
    ];
    compute::launch(&module, Grid::linear(1), &mut args)
}

/// Native Blackwell PDL single-rounding addition `out = bf16(float(routed) + shared)` after
/// `collective::combine` under `DEP`.
pub fn launch_add_bf16_f32(routed: &Tensor, shared: &Tensor, out: &mut Tensor) -> Result<()> {
    let (tokens, hidden) = (out.len(), out.width());
    if tokens == 0 {
        return Ok(());
    }
    let module = compute::module(MOE_EXCHANGE_SM100, &[])?;
    let mut args = [
        Arg::from(0usize),
        Arg::from(0usize),
        Arg::from(0usize),
        Arg::from(0usize),
        Arg::from(0usize),
        Arg::Read(routed),
        Arg::Read(shared),
        Arg::Write(out),
        Arg::from(0usize),
        Arg::from(0usize),
        Arg::from(tokens),
        Arg::from(hidden),
        Arg::from(0usize),
        Arg::from(0usize),
        Arg::from(0usize),
        Arg::from(0usize),
        Arg::from(3usize),
    ];
    compute::launch(&module, Grid::linear(1), &mut args)
}

pub(super) fn register() {
    register::kernel::<Route>("", RouteKernel);
    register::kernel::<Align>("", AlignKernel);
    register::kernel::<ExpertUp>("", ExpertUpKernel);
    register::kernel::<ExpertDown>("", ExpertDownKernel);
    register::kernel::<ExpertDownAccum>("", ExpertDownAccumKernel);
    register::kernel::<RoutedExperts>("", RoutedExpertsKernel);
    register::kernel::<CombineRoutes>("", CombineRoutesKernel);
    register::kernel::<SharedUpSwigluQuant>("", SharedUpSwigluQuantKernel);
    register::kernel::<SharedDownCombine>("", SharedDownCombineKernel);
    register::kernel::<Combine>("", CombineKernel);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grouping_selects_small_large_and_xlarge_tiles_and_round_trips_aligned_len() {
        let held = 384usize;
        for (tokens, expected_tile) in [
            (64, 16),
            (512, 16),
            (1536, 32),
            (2048, 64),
            (4096, 64),
            (8192, 64),
        ] {
            let routes = tokens * 6;
            let g = Grouping::new(routes, held);
            assert_eq!(g.tile, expected_tile, "tokens={tokens}");
            let rt = Grouping::from_aligned(g.elements(), routes, held);
            assert_eq!(rt.tile, g.tile);
            assert_eq!(rt.tiles, g.tiles);
            assert_eq!(rt.capacity, g.capacity);
        }
        // Sharded DEP4 decode/verify and prefill capacities stay in `{SMALL_TILE, LARGE_TILE}` so
        // fused `launch_align_dispatched` (`tile in {16, 32}`) stays active and `512`-row/rank
        // (`expected_local == held * 32`) steps do not jump to `XLARGE_TILE = 64`.
        assert_eq!(Grouping::for_sharded(4 * 256 * 6, 96, 4).tile, 16);
        let sharded_512 = Grouping::for_sharded(4 * 512 * 6, 96, 4);
        assert_eq!(sharded_512.tile, 32);
        assert_eq!(
            Grouping::from_aligned(sharded_512.elements(), 4 * 512 * 6, 96).tile,
            32
        );
        assert_eq!(Grouping::for_sharded(4 * 2048 * 6, 96, 4).tile, 32);
        assert_eq!(expert_down_max_ctas(Grouping::new(512 * 6, held), 148), 296);
        assert_eq!(
            expert_down_max_ctas(Grouping::new(2048 * 6, held), 148),
            148
        );
        assert_eq!(
            expert_down_max_ctas(Grouping::new(4096 * 6, held), 148),
            148
        );
    }
}
