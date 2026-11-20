//! Routed FP4 and shared MXFP8 MoE kernels: routing, alignment, packed expert GEMMs, and combine.

use uniserve::compute::{self, Arg, Constant, File, Grid, Source, Value};
use uniserve::kernel::Kernel;
use uniserve::tensor::{DType, Tensor};
use uniserve::{Error, Result, register};

use super::{DEVICE_SMS, Param, launch, warps};

/// Self-authored Blackwell `sm_100a` CUDA C++ / `tcgen05` MXFP4 MoE cubins.
const MOE_SM100: Source = Source::Cuda {
    files: &[
        File {
            path: "moe_sm100_build.py",
            text: include_str!("../moe_sm100_build.py"),
        },
        File {
            path: "moe_sm100.cu",
            text: include_str!("../moe_sm100.cu"),
        },
    ],
    module: "moe_sm100_build",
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
    held <= 512
        && hidden.is_multiple_of(256)
        && intermediate >= 128
        && intermediate.is_multiple_of(64)
        && matches!(tile, 16 | 32)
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
                warps(4),
            ],
            [tokens, 1, 1],
        )
    }
}

/// The routes up to which a rank's experts group them in tiles of sixteen slots (decode and
/// multi-token speculative verification, where TP4 local routes average <= 16 per expert),
/// beyond which in tiles of thirty-two (large prefills).
const DECODE_ROUTES: usize = 6144;

/// The routes of `routes` routes to `held` experts grouped by expert, each expert's run padded
/// to whole tiles of `tile` slots: [`Align`]'s output, `held` I32 of scratch, the slots' routes
/// and the tiles' experts.
#[derive(Clone, Copy, Debug)]
pub struct Grouping {
    pub held: usize,
    pub capacity: usize,
    pub tiles: usize,
    /// The slots of a tile: the rows of a grouped product's tile, sixteen for a decode's
    /// routes and thirty-two for a prefill's.
    pub tile: usize,
}

impl Grouping {
    pub fn new(routes: usize, held: usize) -> Self {
        let tile = match routes {
            0..=DECODE_ROUTES => 16,
            _ => 32,
        };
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
        let grouping = Grouping::new(routes, a.held);
        if a.held <= 512 && matches!(grouping.tile, 16 | 32) {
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
                    Arg::Integer(routes),
                    Arg::Integer(grouping.capacity),
                    Arg::Integer(grouping.tiles),
                    Arg::Integer(a.first),
                    Arg::Integer(a.held),
                ],
            );
        }

        let chunk = if routes > 1024 { 2048 } else { 1024 };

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
                ("CHUNK", Value::Integer(chunk)),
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
    /// width]` directly for [`ExpertDown`].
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

operator! {
    /// Fused route alignment and one-time self-initializing UE8M0 scale packer for one MoE layer:
    /// packs `up_scale` and `down_scale` into 1D-TMA `32x128b` slabs on the first GPU pass
    /// (`state[0] == 0`), then skips straight into route alignment on every subsequent step with
    /// zero extra kernel launches.
    AlignPacked, AlignPackedArgs = "align_and_pack_sm100" {
        routes: read,
        first: integer,
        held: integer,
        up_scale: read,
        down_scale: read,
        up_packed: write,
        down_packed: write,
        state: write,
        out: write,
    }
}

struct AlignPackedKernel;

impl Kernel<AlignPacked> for AlignPackedKernel {
    fn launch(&self, a: AlignPackedArgs<'_>) -> Result<()> {
        let (tokens, top) = (a.routes.len(), a.routes.width() / 2);
        let routes = tokens * top;
        if routes == 0 {
            return Ok(());
        }
        let grouping = Grouping::new(routes, a.held);
        let up_shape = a.up_scale.shape();
        let dn_shape = a.down_scale.shape();
        let inter = up_shape[1] / 2;
        let up_ks = up_shape[2];
        let dn_rows = dn_shape[1];
        let dn_ks = dn_shape[2];
        launch_moe_cuda(
            &[
                ("kernel", Value::Text("align_and_pack_sm100")),
                ("top", Value::from(top)),
                ("block_m", Value::from(grouping.tile)),
            ],
            [1, 1, 1],
            &mut [
                Arg::Read(a.routes),
                Arg::Write(a.out),
                Arg::Read(a.up_scale),
                Arg::Write(a.up_packed),
                Arg::Read(a.down_scale),
                Arg::Write(a.down_packed),
                Arg::Write(a.state),
                Arg::Integer(routes),
                Arg::Integer(grouping.capacity),
                Arg::Integer(grouping.tiles),
                Arg::Integer(a.first),
                Arg::Integer(a.held),
                Arg::Integer(inter),
                Arg::Integer(up_ks),
                Arg::Integer(dn_rows),
                Arg::Integer(dn_ks),
            ],
        )
    }
}

/// Launches the Blackwell `sm_100a` `tcgen05` `ExpertUp` cubin over pre-packed `ws_pack` scales:
/// - `tokens <= 8, tile == 16` (BS=1): 7-warp direct-A-load `SPLIT_K=2` + SwiGLU-quant reduce.
/// - `8 < tokens <= 128, tile == 16` (BS=8..32): 7-warp direct-A-load `SPLIT_K=1` (zero `gather_a`).
/// - `tokens > 128` or prefill (`tile == 32`): `gather_a_sm100` + 6-warp ALL-TMA `expert_up_sm100`.
#[allow(clippy::too_many_arguments)]
fn launch_sm100_expert_up_packed(
    codes: &Tensor,
    scales: &Tensor,
    aligned: &Tensor,
    routes: &Tensor,
    up_gate: &Tensor,
    ws_pack: &Tensor,
    limit: f32,
    h_codes: &mut Tensor,
    h_scales: &mut Tensor,
    grouping: Grouping,
    top: usize,
) -> Result<()> {
    let tokens = codes.len();
    let width = h_codes.width();
    let depth = codes.width();
    let held = up_gate.len();
    let n_tiles = width.div_ceil(128);
    let (stages, min_ctas, max_ctas) = if grouping.tile == 32 {
        (4, 1, DEVICE_SMS)
    } else {
        (3, 2, 2 * DEVICE_SMS)
    };

    if tokens <= 8 && grouping.tile == 16 && depth >= 256 {
        const SPLIT_K: usize = 2;
        let grid_blocks = (grouping.tiles * n_tiles * SPLIT_K).clamp(1, max_ctas);
        let mut part = Tensor::temporary(&[SPLIT_K, grouping.capacity, 2 * width], DType::F32);
        let mut tmap_ws = Tensor::temporary(&[(grid_blocks + 1) * 256], DType::U8);
        launch_moe_cuda(
            &[
                ("kernel", Value::Text("expert_up_direct_sk_sm100")),
                ("top", Value::from(top)),
                ("block_m", Value::from(grouping.tile)),
                ("stages", Value::Integer(stages)),
                ("min_ctas", Value::Integer(min_ctas)),
                ("split_k", Value::from(SPLIT_K)),
            ],
            [grid_blocks, 1, 1],
            &mut [
                Arg::Read(codes),
                Arg::Read(scales),
                Arg::Read(aligned),
                Arg::Read(up_gate),
                Arg::Read(ws_pack),
                Arg::Write(&mut part),
                Arg::Write(&mut tmap_ws),
                Arg::Integer(width),
                Arg::Integer(depth),
                Arg::Integer(held),
                Arg::Integer(grouping.capacity),
                Arg::Integer(grouping.tiles),
            ],
        )?;
        return launch_moe_cuda(
            &[
                ("kernel", Value::Text("expert_up_sk_reduce_sm100")),
                ("top", Value::from(top)),
                ("block_m", Value::from(grouping.tile)),
                ("split_k", Value::from(SPLIT_K)),
            ],
            [grouping.capacity, 1, 1],
            &mut [
                Arg::Read(&part),
                Arg::Read(aligned),
                Arg::Read(routes),
                Arg::Write(h_codes),
                Arg::Write(h_scales),
                Arg::Integer(width),
                Arg::Float(limit),
                Arg::Integer(held),
                Arg::Integer(grouping.capacity),
            ],
        );
    }

    let grid_blocks = (grouping.tiles * n_tiles).clamp(1, max_ctas);
    if tokens <= 256 && grouping.tile == 16 {
        let mut tmap_ws = Tensor::temporary(&[(grid_blocks + 1) * 256], DType::U8);
        return launch_moe_cuda(
            &[
                ("kernel", Value::Text("expert_up_direct_sm100")),
                ("top", Value::from(top)),
                ("block_m", Value::from(grouping.tile)),
                ("stages", Value::Integer(stages)),
                ("min_ctas", Value::Integer(min_ctas)),
            ],
            [grid_blocks, 1, 1],
            &mut [
                Arg::Read(codes),
                Arg::Read(scales),
                Arg::Read(aligned),
                Arg::Read(routes),
                Arg::Read(up_gate),
                Arg::Read(ws_pack),
                Arg::Write(h_codes),
                Arg::Write(h_scales),
                Arg::Write(&mut tmap_ws),
                Arg::Integer(width),
                Arg::Integer(depth),
                Arg::Float(limit),
                Arg::Integer(held),
                Arg::Integer(grouping.capacity),
                Arg::Integer(grouping.tiles),
            ],
        );
    }

    let mut g_codes = Tensor::temporary(&[grouping.capacity, depth], DType::Fp8);
    let mut g_scales = Tensor::temporary(&[grouping.capacity, depth / 32], DType::U8);
    launch_moe_cuda(
        &[
            ("kernel", Value::Text("gather_a_sm100")),
            ("top", Value::from(top)),
            ("block_m", Value::from(grouping.tile)),
        ],
        [grouping.tiles, 1, 1],
        &mut [
            Arg::Read(codes),
            Arg::Read(scales),
            Arg::Read(aligned),
            Arg::Write(&mut g_codes),
            Arg::Write(&mut g_scales),
            Arg::Integer(depth),
            Arg::Integer(held),
            Arg::Integer(grouping.capacity),
        ],
    )?;

    let mut tmap_ws = Tensor::temporary(&[(grid_blocks + 1) * 384], DType::U8);
    launch_moe_cuda(
        &[
            ("kernel", Value::Text("expert_up_sm100")),
            ("top", Value::from(top)),
            ("block_m", Value::from(grouping.tile)),
            ("stages", Value::Integer(stages)),
            ("min_ctas", Value::Integer(min_ctas)),
        ],
        [grid_blocks, 1, 1],
        &mut [
            Arg::Read(&g_codes),
            Arg::Read(&g_scales),
            Arg::Read(aligned),
            Arg::Read(routes),
            Arg::Read(up_gate),
            Arg::Read(ws_pack),
            Arg::Write(h_codes),
            Arg::Write(h_scales),
            Arg::Write(&mut tmap_ws),
            Arg::Integer(width),
            Arg::Integer(depth),
            Arg::Float(limit),
            Arg::Integer(held),
            Arg::Integer(grouping.capacity),
            Arg::Integer(grouping.tiles),
        ],
    )
}

/// Launches the Blackwell `sm_100a` `tcgen05` `ExpertDown` cubin (`N=256`, pre-packed `ws_pack`).
fn launch_sm100_expert_down_packed(
    h_codes: &Tensor,
    h_scales: &Tensor,
    aligned: &Tensor,
    down: &Tensor,
    ws_pack: &Tensor,
    out: &mut Tensor,
    grouping: Grouping,
) -> Result<()> {
    let (width, depth) = (out.width(), h_codes.width());
    let held = down.len();
    let (stages, min_ctas, max_ctas) = if grouping.tile == 32 {
        (4, 1, DEVICE_SMS)
    } else {
        (3, 2, 2 * DEVICE_SMS)
    };
    let grid_blocks = (grouping.tiles * (width / 256)).clamp(1, max_ctas);
    let mut tmap_ws = Tensor::temporary(&[(grid_blocks + 1) * 256], DType::U8);
    launch_moe_cuda(
        &[
            ("kernel", Value::Text("expert_dn_sm100")),
            ("block_m", Value::from(grouping.tile)),
            ("stages", Value::Integer(stages)),
            ("min_ctas", Value::Integer(min_ctas)),
        ],
        [grid_blocks, 1, 1],
        &mut [
            Arg::Read(h_codes),
            Arg::Read(h_scales),
            Arg::Read(aligned),
            Arg::Read(down),
            Arg::Read(ws_pack),
            Arg::Write(out),
            Arg::Write(&mut tmap_ws),
            Arg::Integer(width),
            Arg::Integer(depth),
            Arg::Integer(held),
            Arg::Integer(grouping.capacity),
            Arg::Integer(grouping.tiles),
        ],
    )
}

operator! {
    /// Pre-packed-scale variant of [`ExpertUp`], reading 1D-TMA-packed UE8M0 scales produced
    /// once by [`AlignPacked`].
    ExpertUpPacked, ExpertUpPackedArgs = "expert_up_packed" {
        codes: read,
        scales: read,
        aligned: read,
        routes: read,
        up_gate: read,
        scale: read,
        limit: float,
        h_codes: write,
        h_scales: write,
    }
}

struct ExpertUpPackedKernel;

impl Kernel<ExpertUpPacked> for ExpertUpPackedKernel {
    fn launch(&self, a: ExpertUpPackedArgs<'_>) -> Result<()> {
        if a.codes.is_empty() {
            return Ok(());
        }
        let top = a.routes.width() / 2;
        let routes = a.codes.len() * top;
        let held = a.up_gate.len();
        let grouping = Grouping::new(routes, held);
        launch_sm100_expert_up_packed(
            a.codes, a.scales, a.aligned, a.routes, a.up_gate, a.scale, a.limit, a.h_codes,
            a.h_scales, grouping, top,
        )
    }
}

operator! {
    /// Pre-packed-scale variant of [`ExpertDown`], reading 1D-TMA-packed UE8M0 scales from
    /// [`EnsurePackedExpertScales`].
    ExpertDownPacked, ExpertDownPackedArgs = "expert_down_packed" {
        h_codes: read,
        h_scales: read,
        aligned: read,
        down: read,
        scale: read,
        out: write,
    }
}

struct ExpertDownPackedKernel;

impl Kernel<ExpertDownPacked> for ExpertDownPackedKernel {
    fn launch(&self, a: ExpertDownPackedArgs<'_>) -> Result<()> {
        let routes = a.out.len();
        if routes == 0 {
            return Ok(());
        }
        let held = a.down.len();
        let grouping = Grouping::new(routes, held);
        launch_sm100_expert_down_packed(
            a.h_codes, a.h_scales, a.aligned, a.down, a.scale, a.out, grouping,
        )
    }
}

struct ExpertUpKernel;

impl Kernel<ExpertUp> for ExpertUpKernel {
    fn launch(&self, a: ExpertUpArgs<'_>) -> Result<()> {
        let (width, top) = (a.h_codes.width(), a.routes.width() / 2);
        let routes = a.codes.len() * top;
        let held = a.up_gate.len();
        let grouping = Grouping::new(routes, held);
        if a.codes.is_empty() {
            return Ok(());
        }

        let swap_grid = routes > DECODE_ROUTES;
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
        let grouping = Grouping::new(routes, held);
        if routes == 0 {
            return Ok(());
        }

        let swap_grid = routes > DECODE_ROUTES;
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

impl Kernel<SharedUpSwigluQuant> for SharedUpSwigluQuantKernel {
    fn launch(&self, a: SharedUpSwigluQuantArgs<'_>) -> Result<()> {
        let rows = a.codes.len();
        if rows == 0 {
            return Ok(());
        }
        let depth = a.codes.width();
        let inter = a.h_codes.width();
        let n_tiles = inter / 64;
        let max_ctas = 3 * DEVICE_SMS;

        if rows <= 512 && depth >= 256 {
            let bm = if rows <= 8 {
                8
            } else if rows <= 32 {
                32
            } else {
                64
            };
            let target_splits = if rows <= 256 { 8 } else { 4 };
            let chunk_k = (depth / 128).div_ceil(target_splits) * 128;
            let splits = depth.div_ceil(chunk_k);
            let tiles_m = rows.div_ceil(bm);
            let grid_blocks = (n_tiles * tiles_m * splits).clamp(1, max_ctas);
            let mut part = Tensor::temporary(&[splits, rows, 2 * inter], DType::F32);
            let mut tmap_ws = Tensor::temporary(&[(grid_blocks + 1) * 256], DType::U8);

            launch_moe_cuda(
                &[
                    ("kernel", Value::Text("shared_up_sk_sm100")),
                    ("bm", Value::from(bm)),
                    ("stages", Value::Integer(3)),
                ],
                [grid_blocks, 1, 1],
                &mut [
                    Arg::Read(a.codes),
                    Arg::Read(a.scales),
                    Arg::Read(a.weight),
                    Arg::Read(a.w_scale),
                    Arg::Write(&mut part),
                    Arg::Write(&mut tmap_ws),
                    Arg::Integer(rows),
                    Arg::Integer(inter),
                    Arg::Integer(depth),
                    Arg::Integer(splits),
                    Arg::Integer(chunk_k),
                ],
            )?;
            return launch_moe_cuda(
                &[("kernel", Value::Text("shared_swiglu_quant_reduce_sm100"))],
                [rows, 1, 1],
                &mut [
                    Arg::Read(&part),
                    Arg::Write(a.h_codes),
                    Arg::Write(a.h_scales),
                    Arg::Integer(rows),
                    Arg::Integer(inter),
                    Arg::Float(a.limit),
                    Arg::Integer(splits),
                ],
            );
        }

        let bm = 64usize;
        let tiles_m = rows.div_ceil(bm);
        let grid_blocks = (n_tiles * tiles_m).clamp(1, max_ctas);
        let mut tmap_ws = Tensor::temporary(&[(grid_blocks + 1) * 256], DType::U8);
        launch_moe_cuda(
            &[
                ("kernel", Value::Text("shared_up_swiglu_quant_sm100")),
                ("bm", Value::from(bm)),
                ("stages", Value::Integer(3)),
            ],
            [grid_blocks, 1, 1],
            &mut [
                Arg::Read(a.codes),
                Arg::Read(a.scales),
                Arg::Read(a.weight),
                Arg::Read(a.w_scale),
                Arg::Write(a.h_codes),
                Arg::Write(a.h_scales),
                Arg::Write(&mut tmap_ws),
                Arg::Integer(rows),
                Arg::Integer(inter),
                Arg::Integer(depth),
                Arg::Float(a.limit),
            ],
        )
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
        let grid_blocks = (n_tiles * tiles_m).clamp(1, 3 * DEVICE_SMS);
        let mut tmap_ws = Tensor::temporary(&[(grid_blocks + 1) * 256], DType::U8);

        launch_moe_cuda(
            &[
                ("kernel", Value::Text("shared_down_combine_sm100")),
                ("bm", Value::from(bm)),
                ("stages", Value::Integer(3)),
                ("top", Value::from(a.top)),
            ],
            [grid_blocks, 1, 1],
            &mut [
                Arg::Read(a.h_codes),
                Arg::Read(a.h_scales),
                Arg::Read(a.weight),
                Arg::Read(a.w_scale),
                Arg::Read(a.products),
                Arg::Write(a.out),
                Arg::Write(&mut tmap_ws),
                Arg::Integer(rows),
                Arg::Integer(width),
                Arg::Integer(depth),
            ],
        )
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

pub(super) fn register() {
    register::kernel::<Route>("", RouteKernel);
    register::kernel::<Align>("", AlignKernel);
    register::kernel::<AlignPacked>("", AlignPackedKernel);
    register::kernel::<ExpertUpPacked>("", ExpertUpPackedKernel);
    register::kernel::<ExpertDownPacked>("", ExpertDownPackedKernel);
    register::kernel::<ExpertUp>("", ExpertUpKernel);
    register::kernel::<ExpertDown>("", ExpertDownKernel);
    register::kernel::<SharedUpSwigluQuant>("", SharedUpSwigluQuantKernel);
    register::kernel::<SharedDownCombine>("", SharedDownCombineKernel);
    register::kernel::<Combine>("", CombineKernel);
}
