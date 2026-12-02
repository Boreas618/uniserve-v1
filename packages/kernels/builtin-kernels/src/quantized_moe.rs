//! The routed experts' sum over quantized stacks (`layers::ops::quantized`): `nvfp4_fused_moe`,
//! over NVFP4 stacks with NVFP4-encoded activations, and `dequant_fused_moe`, over weight-only
//! NVFP4 and FP8-block stacks with 16-bit activations.
//!
//! Both run `fused_moe`'s routed pipeline (`moe`): the step's routes sorted into tiles of one held
//! expert each ([`sort`]), a gated first product and a second product over the tiles, and each
//! token's weighted sum of its routes ([`combine`]). The sort reads the live count, so the rows
//! past it are never computed, and gives a route whose slot this rank does not hold no row, so it
//! adds nothing. What differs is the products, which read the stacks encoded:
//!
//! - `nvfp4_fused_moe` is FlashInfer's trtllm-gen FP4 MoE: the tokens are encoded once under
//!   `hidden_scale` (`nvfp4_quantize`'s program, block scales row-major for the gathering first
//!   product), the first product (`moe/nvfp4_gate_up.cu`) multiplies the codes of both operands
//!   and its epilogue applies the activation and writes the gated rows' NVFP4 encoding under
//!   `gated_scale`, and the second product (`moe/nvfp4_down.cu`) multiplies those codes with the
//!   down stack's into BF16 rows. The tensor scales enter as per-expert alphas a small program
//!   derives on the device (`moe/nvfp4_alphas.py`), so a scale measured in the same step needs no
//!   host read and every launch is the same in a captured graph.
//! - `dequant_fused_moe` runs both products as one Triton program over the sort's tiles
//!   (`moe/dequant_experts.py`), which decodes each expert's weight tile by tile in registers with
//!   the weight-only products' helpers (`linear/dequant/dequant_tile.py`) and accumulates in FP32.

use evoserve::checkpoint::Layout;
use evoserve::compute::{self, Arg, Constant, Grid, Source, Value, collective};
use evoserve::kernel::{Kernel, call};
use evoserve::mesh::Axis;
use evoserve::tensor::{DType, Tensor};
use evoserve::{Error, Result, register};
use layers::ops::{
    ActLinear, ActLinearArgs, DequantFusedMoe, DequantFusedMoeArgs, MX_BLOCK, Mxfp4FusedMoe,
    Mxfp4FusedMoeArgs, Mxfp4SparseExperts, Mxfp4SparseExpertsArgs, NVFP4_BLOCK, Nvfp4FusedMoe,
    Nvfp4FusedMoeArgs, TopkSigmoidArgs, activation,
};

use crate::core::ALL_REDUCE_GATED_RESIDUAL_NORM_BT_BUFFER;

use crate::moe::{
    GEMM_WORKSPACE, SHARED_EXPERT, SigmoidRouter, Sorted, TILE_COLUMNS, TILE_TOKENS, cluster,
    combine, max_tiles, sort, token_tile,
};
use crate::quantized::{
    DEQUANT_BLOCK_N, Packing, dequant_tile, encode_nvfp4, matrix, pointer, require_dense,
    require_half, require_scale, require_unbound,
};
use crate::triton::{
    CUBLAS_WORKSPACE, F32_ARG, F32_PTR_UNALIGNED, I32_ARG, activation_name, bound, extent, fill,
    native_dtype_code, row_stride, start_act_linear_relu2,
};

const NVFP4_ALPHAS: Source = Source::Triton {
    files: &[evoserve::kernel_file!(
        "nvfp4_alphas.py",
        "moe/nvfp4_alphas.py"
    )],
    module: "nvfp4_alphas",
    kernel: "_nvfp4_alphas_kernel",
};

const NVFP4_GATE_UP: Source = Source::Cuda {
    files: &[
        evoserve::kernel_file!("build.py", "moe/nvfp4_gate_up_build.py"),
        evoserve::kernel_file!("nvfp4_options.py", "moe/nvfp4_options.py"),
        evoserve::kernel_file!("nvfp4_gate_up.cu", "moe/nvfp4_gate_up.cu"),
        evoserve::kernel_file!("nvfp4_gate_up.h", "moe/nvfp4_gate_up.h"),
        evoserve::kernel_file!("routed_gemm.h", "moe/routed_gemm.h"),
    ],
    module: "build",
};

const NVFP4_DOWN: Source = Source::Cuda {
    files: &[
        evoserve::kernel_file!("build.py", "moe/nvfp4_down_build.py"),
        evoserve::kernel_file!("nvfp4_options.py", "moe/nvfp4_options.py"),
        evoserve::kernel_file!("nvfp4_down.cu", "moe/nvfp4_down.cu"),
        evoserve::kernel_file!("nvfp4_down.h", "moe/nvfp4_down.h"),
        evoserve::kernel_file!("routed_gemm.h", "moe/routed_gemm.h"),
    ],
    module: "build",
};

const MXFP8_ROWS: Source = Source::Triton {
    files: &[evoserve::kernel_file!("mxfp8_rows.py", "moe/mxfp8_rows.py")],
    module: "mxfp8_rows",
    kernel: "_mxfp8_rows_kernel",
};

const MXFP4_UP: Source = Source::Cuda {
    files: &[
        evoserve::kernel_file!("build.py", "moe/mxfp4_up_build.py"),
        evoserve::kernel_file!("mxfp4_options.py", "moe/mxfp4_options.py"),
        evoserve::kernel_file!("mxfp4_up.cu", "moe/mxfp4_up.cu"),
        evoserve::kernel_file!("mxfp4_up.h", "moe/mxfp4_up.h"),
        evoserve::kernel_file!("routed_gemm.h", "moe/routed_gemm.h"),
    ],
    module: "build",
};

const MXFP4_DOWN: Source = Source::Cuda {
    files: &[
        evoserve::kernel_file!("build.py", "moe/mxfp4_down_build.py"),
        evoserve::kernel_file!("mxfp4_options.py", "moe/mxfp4_options.py"),
        evoserve::kernel_file!("mxfp4_down.cu", "moe/mxfp4_down.cu"),
        evoserve::kernel_file!("mxfp4_down.h", "moe/mxfp4_down.h"),
        evoserve::kernel_file!("routed_gemm.h", "moe/routed_gemm.h"),
    ],
    module: "build",
};

const COMBINE_NORMED: Source = Source::Triton {
    files: &[evoserve::kernel_file!(
        "combine_normed.py",
        "moe/combine_normed.py"
    )],
    module: "combine_normed",
    kernel: "_combine_normed_kernel",
};

/// The blocks of 32 elements one MXFP8 encoding program covers.
const MXFP8_BLOCKS: usize = 16;

const DEQUANT_EXPERTS: Source = Source::Triton {
    files: &[
        evoserve::kernel_file!("dequant_experts.py", "moe/dequant_experts.py"),
        evoserve::kernel_file!("dequant_tile.py", "linear/dequant/dequant_tile.py"),
        evoserve::kernel_file!("act_and_mul.py", "element/activation/act_and_mul.py"),
    ],
    module: "dequant_experts",
    kernel: "_dequant_experts_kernel",
};

/// The experts one alphas program covers.
const ALPHAS_BLOCK: usize = 256;

/// The sort's tiles a weight-only product runs, which are its programs' rows: the two row tiles
/// of the dense weight-only product ([`dequant_tile`]), sixteen rows for a decode step's
/// handful of routes an expert and thirty-two for more.
const DEQUANT_TILES: [usize; 2] = [16, 32];

pub(crate) fn register() {
    register::kernel::<Nvfp4FusedMoe>("", Nvfp4Experts);
    register::kernel::<Mxfp4FusedMoe>("", Mxfp4Experts);
    register::kernel::<Mxfp4SparseExperts>("", Mxfp4SparseExpertsKernel);
    register::kernel::<DequantFusedMoe>("", DequantExperts);
}

/// The routing every routed experts' sum reads (`FusedMoe`'s arguments), checked against the
/// `tokens` hidden rows and the `held` experts of the stacks.
struct Routing<'a> {
    ids: &'a Tensor,
    weights: &'a Tensor,
    live: &'a Tensor,
    experts: usize,
    first: usize,
    held: usize,
}

impl Routing<'_> {
    /// The routes of a token, refusing routing other than `[tokens, top]` U32 slots with their
    /// weights, a `[1]` U32 live count or none, and a slot window inside the block's slots.
    fn top(&self, operator: &str, tokens: usize) -> Result<usize> {
        let top = self.ids.width();
        require_dense(operator, "ids", self.ids, &[tokens, top], &[DType::U32])?;
        require_dense(
            operator,
            "weights",
            self.weights,
            &[tokens, top],
            &[DType::F32, DType::Bf16, DType::F16],
        )?;
        if self.live.is_bound() {
            require_dense(operator, "live", self.live, &[1], &[DType::U32])?;
        }
        if self.held == 0 || self.first + self.held > self.experts {
            return Err(Error::new(format!(
                "{operator}: the stacks hold {} experts from slot {} of a block of {} slots",
                self.held, self.first, self.experts
            )));
        }
        Ok(top)
    }

    /// The step's routes sorted into tiles of `tile` rows.
    fn sort(&self, tile: usize) -> Result<Sorted> {
        sort(
            self.ids,
            self.weights,
            self.live,
            (self.experts, self.first, self.held),
            tile,
        )
    }
}

/// The `[held, rows, columns]` extents of an expert stack.
fn stack(operator: &str, what: &str, tensor: &Tensor) -> Result<[usize; 3]> {
    match tensor.shape()[..] {
        [held, rows, columns] => Ok([held, rows, columns]),
        ref other => Err(Error::new(format!(
            "{operator}: {what} is {other:?}, not a [held, rows, columns] stack"
        ))),
    }
}

/// `nvfp4_fused_moe`: the alphas, the tokens' encoding, the sort, trtllm-gen's two routed
/// block-scaled products and the combine.
struct Nvfp4Experts;

impl Kernel<Nvfp4FusedMoe> for Nvfp4Experts {
    fn launch(&self, a: Nvfp4FusedMoeArgs<'_>) -> Result<()> {
        const NAME: &str = "nvfp4_fused_moe";

        // The second product writes BF16 rows (the library's E2M1 second products are BF16-output
        // kernels), which the combine sums into an output of their type.
        if a.hidden.dtype() != DType::Bf16 {
            return Err(Error::new(format!(
                "{NAME}: hidden is {}; the NVFP4 products serve bf16 rows",
                a.hidden.dtype().name()
            )));
        }
        let (tokens, hidden) = matrix(NAME, "hidden", a.hidden)?;
        let [held, gated, _] = stack(NAME, "up_gate", a.up_gate)?;
        let width = gated / 2;

        // The products tile both stacks' rows (`2 · width` and `hidden`) by the MMA's 128 weight
        // rows, and contract whole 128x4 scale atoms (64 elements) of `hidden` and `width`. The
        // stacks' layouts pad an expert's width to them (`Nvfp4FusedMoe::UP_GATE`, `DOWN`).
        if !(2 * width).is_multiple_of(TILE_COLUMNS) || !hidden.is_multiple_of(TILE_COLUMNS) {
            return Err(Error::new(format!(
                "{NAME}: experts of {width} columns over {hidden} features; both stacks' rows \
                 (2 · width and hidden) are whole {TILE_COLUMNS}-row tiles, as the stacks' \
                 layouts pad an expert's width"
            )));
        }
        let blocks = |rows: usize, columns: usize| [held, rows, columns / NVFP4_BLOCK];
        require_dense(
            NAME,
            "up_gate",
            a.up_gate,
            &[held, 2 * width, hidden / 2],
            &[DType::U8],
        )?;
        require_dense(
            NAME,
            "up_gate_scales",
            a.up_gate_scales,
            &Nvfp4FusedMoe::UP_GATE_SCALES.extents(&blocks(2 * width, hidden)),
            &[DType::U8, DType::Fp8],
        )?;
        require_dense(
            NAME,
            "up_gate_scale",
            a.up_gate_scale,
            &[2, held],
            &[DType::F32],
        )?;
        require_dense(
            NAME,
            "down",
            a.down,
            &[held, hidden, width / 2],
            &[DType::U8],
        )?;
        require_dense(
            NAME,
            "down_scales",
            a.down_scales,
            &Nvfp4FusedMoe::DOWN_SCALES.extents(&blocks(hidden, width)),
            &[DType::U8, DType::Fp8],
        )?;
        require_dense(NAME, "down_scale", a.down_scale, &[held], &[DType::F32])?;
        require_scale(NAME, "hidden_scale", a.hidden_scale)?;
        require_scale(NAME, "gated_scale", a.gated_scale)?;

        let routing = Routing {
            ids: a.ids,
            weights: a.weights,
            live: a.live,
            experts: a.experts,
            first: a.first,
            held,
        };
        let top = routing.top(NAME, tokens)?;
        require_dense(NAME, "out", a.out, &[tokens, hidden], &[DType::Bf16])?;
        let activation = match a.activation {
            activation::SILU | activation::GELU_TANH => activation_name(a.activation)?,
            other => {
                return Err(Error::new(format!(
                    "{NAME}: the products' epilogues gate with silu or gelu_tanh, not {}",
                    activation_name(other)?
                )));
            }
        };
        // A step of no rows writes nothing; a token with no routes gets zeros, since the output
        // is written whole.
        if tokens == 0 {
            return Ok(());
        }
        if top == 0 {
            return fill(a.out, 0.0);
        }

        // The tensor scales as the products multiply them, derived on the device.
        let mut up_alpha = Tensor::temporary(&[held], DType::F32);
        let mut gate_alpha = Tensor::temporary(&[held], DType::F32);
        let mut down_alpha = Tensor::temporary(&[held], DType::F32);
        let alphas = compute::module(
            NVFP4_ALPHAS,
            &[
                ("hidden_scale_ptr", pointer(a.hidden_scale)),
                ("gated_scale_ptr", pointer(a.gated_scale)),
                ("up_gate_scale_ptr", pointer(a.up_gate_scale)),
                ("down_scale_ptr", pointer(a.down_scale)),
                ("up_ptr", pointer(&up_alpha)),
                ("gate_ptr", pointer(&gate_alpha)),
                ("down_ptr", pointer(&down_alpha)),
                ("held", I32_ARG),
                ("BLOCK", Value::from(ALPHAS_BLOCK)),
                ("num_warps", Value::Integer(4)),
            ],
        )?;
        compute::launch(
            &alphas,
            Grid::linear(held.div_ceil(ALPHAS_BLOCK)),
            &mut [
                Arg::Read(a.hidden_scale),
                Arg::Read(a.gated_scale),
                Arg::Read(a.up_gate_scale),
                Arg::Read(a.down_scale),
                Arg::Write(&mut up_alpha),
                Arg::Write(&mut gate_alpha),
                Arg::Write(&mut down_alpha),
                Arg::from(held),
            ],
        )?;

        // The tokens' encoding, block scales row-major: the first product gathers each permuted
        // row's token, codes and scales alike.
        let mut x_values = Tensor::temporary(&[tokens, hidden / 2], DType::U8);
        let mut x_scales = Tensor::temporary(&[tokens, hidden / NVFP4_BLOCK], DType::U8);
        encode_nvfp4(
            a.hidden,
            a.hidden_scale,
            &mut x_values,
            &mut x_scales,
            Layout::ROW_MAJOR,
        )?;

        // The tile is FlashInfer's for the step's extents; the library holds NVFP4 kernels of
        // every tile in clusters of one, and of two where the extents fill them.
        let tile = token_tile(tokens * top, held, &TILE_TOKENS);
        let (cluster_rows, cluster_columns) = cluster(tile, (width, hidden));
        let Sorted {
            rows,
            tile_to_expert,
            tile_to_limit,
            expanded_to_permuted,
            permuted_to_token,
            padded,
            working,
            ..
        } = routing.sort(tile)?;

        let constants = |gated: bool| -> Vec<Constant> {
            let mut constants: Vec<Constant> = vec![
                ("hidden", Value::from(hidden)),
                ("intermediate", Value::from(width)),
                ("experts", Value::from(held)),
                ("top", Value::from(top)),
                ("tile", Value::from(vec![tile as i64, TILE_COLUMNS as i64])),
                (
                    "cluster",
                    Value::from(vec![cluster_rows as i64, cluster_columns as i64]),
                ),
            ];
            if gated {
                constants.push(("activation", Value::Text(activation)));
            }
            constants
        };
        // The extents and the tactic both products' calls end with.
        let tactic = || {
            [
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
            ]
        };

        // The gated rows, encoded by the first product's epilogue. Their block scales are in the
        // 8x4 or the 128x4 tiles of the token tile's second product; the 128x4 extents of the
        // permuted rows hold either, since the rows are whole tiles.
        let mut gated = Tensor::temporary(&[rows, width / 2], DType::U8);
        let mut gated_scales = Tensor::temporary(
            &Nvfp4FusedMoe::DOWN_SCALES.extents(&[rows, width / NVFP4_BLOCK]),
            DType::U8,
        );
        let mut workspace = Tensor::temporary(&[GEMM_WORKSPACE], DType::U8);
        let gate_up = compute::module(NVFP4_GATE_UP, &constants(true))?;
        let mut arguments = vec![
            Arg::Read(&x_values),
            Arg::Read(&x_scales),
            Arg::Read(a.up_gate),
            Arg::Read(a.up_gate_scales),
            Arg::Read(&up_alpha),
            Arg::Read(&gate_alpha),
            Arg::Read(&tile_to_expert),
            Arg::Read(&tile_to_limit),
            Arg::Read(&permuted_to_token),
            Arg::Read(&working),
            Arg::Read(&padded),
            Arg::Write(&mut gated),
            Arg::Write(&mut gated_scales),
            Arg::Write(&mut workspace),
            Arg::from(GEMM_WORKSPACE),
        ];
        arguments.extend(tactic());
        arguments.push(Arg::from(native_dtype_code(DType::U8)));
        compute::launch(&gate_up, Grid::linear(1), &mut arguments)?;
        drop((x_values, x_scales, up_alpha, gate_alpha, permuted_to_token));

        let mut products = Tensor::temporary(&[rows, hidden], DType::Bf16);
        let down = compute::module(NVFP4_DOWN, &constants(false))?;
        let mut arguments = vec![
            Arg::Read(&gated),
            Arg::Read(&gated_scales),
            Arg::Read(a.down),
            Arg::Read(a.down_scales),
            Arg::Read(&down_alpha),
            Arg::Read(&tile_to_expert),
            Arg::Read(&tile_to_limit),
            Arg::Read(&working),
            Arg::Read(&padded),
            Arg::Write(&mut products),
            Arg::Write(&mut workspace),
            Arg::from(GEMM_WORKSPACE),
        ];
        arguments.extend(tactic());
        arguments.push(Arg::from(native_dtype_code(DType::Bf16)));
        compute::launch(&down, Grid::linear(1), &mut arguments)?;
        drop((gated, gated_scales, down_alpha, workspace));
        drop((tile_to_expert, tile_to_limit, padded, working));

        combine(&products, &expanded_to_permuted, a.weights, a.out)
    }
}

/// Validated MXFP4 expert stacks shared by `mxfp4_fused_moe` and `mxfp4_sparse_experts`.
struct Mxfp4Stacks<'a> {
    up: &'a Tensor,
    up_scales: &'a Tensor,
    down: &'a Tensor,
    down_scales: &'a Tensor,
    norm: &'a Tensor,
    eps: f32,
    activation: &'static str,
    held: usize,
    up_rows: usize,
    width: usize,
}

#[allow(clippy::too_many_arguments)]
fn validate_mxfp4_stacks<'a>(
    name: &str,
    hidden: usize,
    up: &'a Tensor,
    up_scales: &'a Tensor,
    down: &'a Tensor,
    down_scales: &'a Tensor,
    norm: &'a Tensor,
    eps: f32,
    activation_code: usize,
) -> Result<Mxfp4Stacks<'a>> {
    let gated = activation::gated(activation_code);
    let activation = match activation_code {
        activation::RELU2 => "relu2",
        activation::SILU => "silu",
        other => {
            return Err(Error::new(format!(
                "{name}: the products' epilogues apply relu2 or gate with silu, not code {other}"
            )));
        }
    };
    let [held, up_rows, _] = stack(name, "up", up)?;
    let width = match gated {
        true => up_rows / 2,
        false => up_rows,
    };

    // The products tile both stacks' rows by the MMA's 128 weight rows and contract whole
    // 128x4 scale atoms (4 blocks of 32 elements) of `hidden` and `width`.
    if !up_rows.is_multiple_of(TILE_COLUMNS)
        || !hidden.is_multiple_of(TILE_COLUMNS)
        || !width.is_multiple_of(4 * MX_BLOCK)
    {
        return Err(Error::new(format!(
            "{name}: experts of {width} columns over {hidden} features; the up stack's rows \
             ({up_rows}) and hidden are whole {TILE_COLUMNS}-row tiles and the width whole \
             {}-element scale atoms",
            4 * MX_BLOCK
        )));
    }
    let blocks = |rows: usize, columns: usize| [held, rows, columns / MX_BLOCK];
    require_dense(name, "up", up, &[held, up_rows, hidden / 2], &[DType::U8])?;
    require_dense(
        name,
        "up_scales",
        up_scales,
        &Mxfp4FusedMoe::up_scales(activation_code).extents(&blocks(up_rows, hidden)),
        &[DType::U8],
    )?;
    require_dense(name, "down", down, &[held, hidden, width / 2], &[DType::U8])?;
    require_dense(
        name,
        "down_scales",
        down_scales,
        &Mxfp4FusedMoe::DOWN_SCALES.extents(&blocks(hidden, width)),
        &[DType::U8],
    )?;
    if norm.is_bound() {
        require_dense(name, "norm", norm, &[held, hidden], &[DType::F32])?;
    }

    Ok(Mxfp4Stacks {
        up,
        up_scales,
        down,
        down_scales,
        norm,
        eps,
        activation,
        held,
        up_rows,
        width,
    })
}

/// Encodes `hidden` (`[tokens, hidden]` BF16) to MXFP8 and sorts `routing` into `tile`-row tiles,
/// using the 1-launch fused PDL `evoserve_sort_mxfp8_bf16` kernel when within its shared-memory
/// bounds.
fn encode_and_sort_mxfp4(
    routing: &Routing<'_>,
    tile: usize,
    hidden: &Tensor,
) -> Result<(Tensor, Tensor, Sorted)> {
    let tokens = hidden.len();
    let cols = hidden.width();
    let routes = tokens * routing.ids.width();
    let mut x_codes = Tensor::temporary(&[tokens, cols], DType::U8);
    let mut x_scales = Tensor::temporary(&[tokens, cols / MX_BLOCK], DType::U8);
    let sorted = if routes <= SORT_MXFP8_MAX_ROUTES
        && routing.held <= SORT_MXFP8_MAX_EXPERTS
        && hidden.dtype() == DType::Bf16
        && cols.is_multiple_of(MX_BLOCK)
        && row_stride(hidden).is_multiple_of(8)
        && hidden.strides().last() == Some(&1)
        && x_codes.strides() == [cols, 1]
        && x_scales.strides() == [cols / MX_BLOCK, 1]
    {
        sort_and_mxfp8_bf16(routing, tile, hidden, &mut x_codes, &mut x_scales)?
    } else {
        encode_mxfp8(hidden, &mut x_codes, &mut x_scales)?;
        routing.sort(tile)?
    };
    Ok((x_codes, x_scales, sorted))
}

struct DirectPublish<'a> {
    axis: Axis,
    mode: usize,
    shared_out: &'a Tensor,
}

/// Executes trtllm-gen MXFP4 `up` and `down` routed GEMMs followed by weighted (optionally
/// expert-RMSNormed) combine into `out`.
#[allow(clippy::too_many_arguments)]
fn launch_mxfp4_gemms_and_combine(
    stacks: &Mxfp4Stacks<'_>,
    tokens: usize,
    hidden: usize,
    top: usize,
    tile: usize,
    (cluster_rows, cluster_columns): (usize, usize),
    x_codes: Tensor,
    x_scales: Tensor,
    sorted: Sorted,
    weights: &Tensor,
    out: &mut Tensor,
    publish: Option<DirectPublish<'_>>,
) -> Result<()> {
    let Sorted {
        rows,
        tile_to_expert,
        tile_to_limit,
        expanded_to_permuted,
        permuted_to_token,
        padded,
        working,
        ..
    } = sorted;
    let constants = |first: bool| -> Vec<Constant> {
        let mut constants: Vec<Constant> = vec![
            ("hidden", Value::from(hidden)),
            ("intermediate", Value::from(stacks.width)),
            ("experts", Value::from(stacks.held)),
            ("top", Value::from(top)),
            ("tile", Value::from(vec![tile as i64, TILE_COLUMNS as i64])),
            (
                "cluster",
                Value::from(vec![cluster_rows as i64, cluster_columns as i64]),
            ),
        ];
        if first {
            constants.push(("activation", Value::Text(stacks.activation)));
        }
        constants
    };
    let tactic = || {
        [
            Arg::from(tokens),
            Arg::from(rows),
            Arg::from(hidden),
            Arg::from(stacks.width),
            Arg::from(stacks.held),
            Arg::from(top),
            Arg::from(tile),
            Arg::from(TILE_COLUMNS),
            Arg::from(cluster_rows),
            Arg::from(cluster_columns),
        ]
    };

    // The activated rows, MXFP8-encoded by the first product's epilogue, their block scales
    // in the layout of the token tile's second product; the 128x4 extents of the permuted
    // rows hold either layout, since the rows are whole tiles.
    let mut activated = Tensor::temporary(&[rows, stacks.width], DType::U8);
    let mut activated_scales = Tensor::temporary(
        &Mxfp4FusedMoe::DOWN_SCALES.extents(&[rows, stacks.width / MX_BLOCK]),
        DType::U8,
    );
    let mut workspace = Tensor::temporary(&[GEMM_WORKSPACE], DType::U8);
    let up = compute::module(MXFP4_UP, &constants(true))?;
    let mut arguments = vec![
        Arg::Read(&x_codes),
        Arg::Read(&x_scales),
        Arg::Read(stacks.up),
        Arg::Read(stacks.up_scales),
        Arg::Read(&tile_to_expert),
        Arg::Read(&tile_to_limit),
        Arg::Read(&permuted_to_token),
        Arg::Read(&working),
        Arg::Read(&padded),
        Arg::Write(&mut activated),
        Arg::Write(&mut activated_scales),
        Arg::Write(&mut workspace),
        Arg::from(GEMM_WORKSPACE),
    ];
    arguments.extend(tactic());
    arguments.push(Arg::from(native_dtype_code(DType::U8)));
    compute::launch(&up, Grid::linear(1), &mut arguments)?;
    drop((x_codes, x_scales, permuted_to_token));

    let mut products = Tensor::temporary(&[rows, hidden], DType::Bf16);
    let down = compute::module(MXFP4_DOWN, &constants(false))?;
    let mut arguments = vec![
        Arg::Read(&activated),
        Arg::Read(&activated_scales),
        Arg::Read(stacks.down),
        Arg::Read(stacks.down_scales),
        Arg::Read(&tile_to_expert),
        Arg::Read(&tile_to_limit),
        Arg::Read(&working),
        Arg::Read(&padded),
        Arg::Write(&mut products),
        Arg::Write(&mut workspace),
        Arg::from(GEMM_WORKSPACE),
    ];
    arguments.extend(tactic());
    arguments.push(Arg::from(native_dtype_code(DType::Bf16)));
    compute::launch(&down, Grid::linear(1), &mut arguments)?;
    drop((activated, activated_scales, workspace));
    drop((tile_to_limit, padded, working));

    match (stacks.norm.is_bound(), publish) {
        (false, Some(_)) => Err(Error::new(
            "mxfp4_sparse_experts: direct ar_grn publish requires a bound per-expert norm",
        )),
        (false, None) => combine(&products, &expanded_to_permuted, weights, out),
        (true, Some(pub_cfg)) => combine_normed_ar_grn(
            &products,
            (&expanded_to_permuted, weights, &tile_to_expert),
            (stacks.norm, stacks.eps),
            tile,
            pub_cfg,
            out,
        ),
        (true, None) => combine_normed(
            &products,
            (&expanded_to_permuted, weights, &tile_to_expert),
            (stacks.norm, stacks.eps),
            tile,
            out,
        ),
    }
}

/// `mxfp4_fused_moe`: the tokens' MXFP8 encoding, the sort, trtllm-gen's two routed
/// block-scaled products and the combine, normalizing each route by its expert's output norm
/// when the block states one.
struct Mxfp4Experts;

impl Kernel<Mxfp4FusedMoe> for Mxfp4Experts {
    fn launch(&self, a: Mxfp4FusedMoeArgs<'_>) -> Result<()> {
        const NAME: &str = "mxfp4_fused_moe";

        if a.hidden.dtype() != DType::Bf16 {
            return Err(Error::new(format!(
                "{NAME}: hidden is {}; the MXFP4 products serve bf16 rows",
                a.hidden.dtype().name()
            )));
        }
        let (tokens, hidden) = matrix(NAME, "hidden", a.hidden)?;
        let stacks = validate_mxfp4_stacks(
            NAME,
            hidden,
            a.up,
            a.up_scales,
            a.down,
            a.down_scales,
            a.norm,
            a.eps,
            a.activation,
        )?;
        let routing = Routing {
            ids: a.ids,
            weights: a.weights,
            live: a.live,
            experts: a.experts,
            first: a.first,
            held: stacks.held,
        };
        let top = routing.top(NAME, tokens)?;
        require_dense(NAME, "out", a.out, &[tokens, hidden], &[DType::Bf16])?;
        if tokens == 0 {
            return Ok(());
        }
        if top == 0 {
            return fill(a.out, 0.0);
        }

        // Size the MXFP4 token tile against the global expert count (`a.experts`) rather than the
        // rank-local `held` count so EP ranks do not over-select 32/64-row tiles, and enable
        // SM100 2-CTA cluster MMA (`c2x1x1`: `m256x16x32` s6 / `m256x32x32` s5) starting at
        // `tile = 16` whenever both stacks' output rows are divisible by 256.
        let routes = tokens * top;
        let can_cluster = stacks.up_rows.is_multiple_of(256) && hidden.is_multiple_of(256);
        let tile = mxfp4_token_tile(routes, a.experts, can_cluster);
        let cluster = mxfp4_cluster(tile, can_cluster);

        let (x_codes, x_scales, sorted) = encode_and_sort_mxfp4(&routing, tile, a.hidden)?;
        launch_mxfp4_gemms_and_combine(
            &stacks, tokens, hidden, top, tile, cluster, x_codes, x_scales, sorted, a.weights,
            a.out, None,
        )
    }
}

/// `mxfp4_sparse_experts`: overlaps the ungated shared expert's `relu2` activation + cuBLASLt
/// down-projection on the forward's branch stream (`compute::start`) with `topk_sigmoid` +
/// `evoserve_sort_mxfp8_bf16` (0 TMEM) on the main stream, joining strictly before `mxfp4_up` so
/// 2-CTA `tcgen05` cluster GEMMs never run concurrently with another tensor-core kernel.
struct Mxfp4SparseExpertsKernel;

impl Kernel<Mxfp4SparseExperts> for Mxfp4SparseExpertsKernel {
    fn launch(&self, a: Mxfp4SparseExpertsArgs<'_>) -> Result<()> {
        const NAME: &str = "mxfp4_sparse_experts";

        if a.hidden.dtype() != DType::Bf16 {
            return Err(Error::new(format!(
                "{NAME}: hidden is {}; the MXFP4 products serve bf16 rows",
                a.hidden.dtype().name()
            )));
        }
        let (tokens, hidden) = matrix(NAME, "hidden", a.hidden)?;
        let stacks = validate_mxfp4_stacks(
            NAME,
            hidden,
            a.up,
            a.up_scales,
            a.down,
            a.down_scales,
            a.norm,
            a.eps,
            a.activation,
        )?;
        if a.scores.shape() != [tokens, a.experts] {
            return Err(Error::new(format!(
                "{NAME}: scores is {:?}, [{tokens}, {}] expected",
                a.scores.shape(),
                a.experts
            )));
        }
        if a.live.is_bound() {
            require_dense(NAME, "live", a.live, &[1], &[DType::U32])?;
        }
        if stacks.held == 0 || a.first + stacks.held > a.experts {
            return Err(Error::new(format!(
                "{NAME}: the stacks hold {} experts from slot {} of a block of {} slots",
                stacks.held, a.first, a.experts
            )));
        }
        let [mid_rows, shared_k] = a.shared_mid.shape()[..] else {
            return Err(Error::new(format!(
                "{NAME}: shared_mid is {:?}, [{tokens}, shared_k] expected",
                a.shared_mid.shape()
            )));
        };
        if mid_rows != tokens {
            return Err(Error::new(format!(
                "{NAME}: shared_mid has {mid_rows} rows, {tokens} expected"
            )));
        }
        let expected_down = if a.shared_transposed {
            [shared_k, hidden]
        } else {
            [hidden, shared_k]
        };
        if a.shared_down.shape() != expected_down {
            return Err(Error::new(format!(
                "{NAME}: shared_down is {:?}, {expected_down:?} expected",
                a.shared_down.shape()
            )));
        }
        require_dense(NAME, "out", a.out, &[tokens, hidden], &[DType::Bf16])?;
        require_dense(
            NAME,
            "shared_out",
            a.shared_out,
            &[tokens, hidden],
            &[DType::Bf16],
        )?;
        if tokens == 0 {
            return Ok(());
        }

        let run_shared_sync = |shared_out: &mut Tensor| -> Result<()> {
            if shared_k == 0 {
                return fill(shared_out, 0.0);
            }
            call::<ActLinear>(ActLinearArgs {
                input: a.shared_mid,
                weight: a.shared_down,
                activation: a.shared_activation,
                transposed: a.shared_transposed,
                out: shared_out,
            })
        };

        if a.top == 0 {
            run_shared_sync(a.shared_out)?;
            return fill(a.out, 0.0);
        }

        let routes = tokens * a.top;
        let can_cluster = stacks.up_rows.is_multiple_of(256) && hidden.is_multiple_of(256);
        let tile = mxfp4_token_tile(routes, a.experts, can_cluster);
        let cluster = mxfp4_cluster(tile, can_cluster);

        let can_overlap_shared = shared_k > 0
            && a.shared_activation == activation::RELU2
            && matches!(a.shared_mid.dtype(), DType::Bf16 | DType::F32)
            && a.shared_down.dtype() == DType::Bf16
            && a.shared_out.dtype() == DType::Bf16
            && a.shared_mid.strides().last() == Some(&1)
            && a.shared_down.strides().last() == Some(&1)
            && a.shared_out.strides().last() == Some(&1);

        let (weights, x_codes, x_scales, sorted) = if can_overlap_shared {
            let mut shared_activated = Tensor::temporary(&[tokens, shared_k], DType::Bf16);
            let mut shared_workspace = Tensor::temporary(&[CUBLAS_WORKSPACE], DType::U8);
            let started = start_act_linear_relu2(
                a.shared_mid,
                a.shared_down,
                a.shared_out,
                &mut shared_activated,
                &mut shared_workspace,
                a.shared_transposed,
                1.0,
            )?;

            let mut ids = Tensor::temporary(&[tokens, a.top], DType::U32);
            let mut weights = Tensor::temporary(&[tokens, a.top], DType::F32);
            SigmoidRouter.launch(TopkSigmoidArgs {
                scores: a.scores,
                bias: a.bias,
                top: a.top,
                renormalize: a.renormalize,
                scale: a.scale,
                rounded: a.rounded,
                slots: a.slots,
                block: a.block,
                ids: &mut ids,
                weights: &mut weights,
            })?;
            let routing = Routing {
                ids: &ids,
                weights: &weights,
                live: a.live,
                experts: a.experts,
                first: a.first,
                held: stacks.held,
            };
            let (x_codes, x_scales, sorted) = encode_and_sort_mxfp4(&routing, tile, a.hidden)?;
            drop(ids);

            // Join strictly before `mxfp4_up` so the branch-stream cuBLASLt matmul never overlaps
            // 2-CTA `tcgen05` cluster GEMMs, and release the shared scratch before MoE GEMM alloc.
            started.wait()?;
            drop((shared_activated, shared_workspace));
            (weights, x_codes, x_scales, sorted)
        } else {
            run_shared_sync(a.shared_out)?;
            let mut ids = Tensor::temporary(&[tokens, a.top], DType::U32);
            let mut weights = Tensor::temporary(&[tokens, a.top], DType::F32);
            SigmoidRouter.launch(TopkSigmoidArgs {
                scores: a.scores,
                bias: a.bias,
                top: a.top,
                renormalize: a.renormalize,
                scale: a.scale,
                rounded: a.rounded,
                slots: a.slots,
                block: a.block,
                ids: &mut ids,
                weights: &mut weights,
            })?;
            let routing = Routing {
                ids: &ids,
                weights: &weights,
                live: a.live,
                experts: a.experts,
                first: a.first,
                held: stacks.held,
            };
            let (x_codes, x_scales, sorted) = encode_and_sort_mxfp4(&routing, tile, a.hidden)?;
            drop(ids);
            (weights, x_codes, x_scales, sorted)
        };

        let publish = if a.publish_mode != 0 {
            let axis = Axis::of(a.publish_axis as u32).ok_or_else(|| {
                Error::new(format!(
                    "{NAME}: unknown publish_axis {}",
                    a.publish_axis
                ))
            })?;
            if a.publish_mode != 2 {
                return Err(Error::new(format!(
                    "{NAME}: unsupported publish_mode {}",
                    a.publish_mode
                )));
            }
            Some(DirectPublish {
                axis,
                mode: a.publish_mode,
                shared_out: a.shared_out,
            })
        } else {
            None
        };

        launch_mxfp4_gemms_and_combine(
            &stacks, tokens, hidden, a.top, tile, cluster, x_codes, x_scales, sorted, &weights,
            a.out, publish,
        )
    }
}

/// The token tile for `mxfp4_fused_moe`, sized from expected routes per global expert
/// (`routes / experts`) to balance MXFP4 weight-read reuse against padded MMA/output traffic
/// across SM100's 2-CTA pipeline depths (`t8 c1x1 K512 s3`, `t16 c2x1 s6`, `t32 c2x1 s5`,
/// `t64 c2x1 s4`, `t128 c2x1 R128c4`). When output rows do not divide 256 (`!can_cluster`),
/// `trtllm-gen-bmm` only provides 1-CTA MXFP4 cubins up to `tile = 32`.
fn mxfp4_token_tile(routes: usize, experts: usize, can_cluster: bool) -> usize {
    let experts = experts.max(1);
    let even = routes / experts;
    let raw = if routes < experts {
        8
    } else if even <= 6 {
        16
    } else if even <= 24 {
        32
    } else if even <= 48 {
        64
    } else {
        128
    };
    if can_cluster { raw } else { raw.min(32) }
}

/// The thread-block cluster for `mxfp4_fused_moe`: 2-CTA MMA (`(2, 1)`) from `tile = 16` up
/// whenever both stacks' row extents divide 256 (`can_cluster`), otherwise `(1, 1)`.
fn mxfp4_cluster(tile: usize, can_cluster: bool) -> (usize, usize) {
    match tile >= 16 && can_cluster {
        true => (2, 1),
        false => (1, 1),
    }
}

/// Maximum expanded routes and held experts served by the 1-launch fused `evoserve_sort_mxfp8_bf16`
/// kernel (`kChunk = 8192`, `local_experts <= 256` -> `<= 18.5 KiB` dynamic shared memory).
const SORT_MXFP8_MAX_ROUTES: usize = 8192;
const SORT_MXFP8_MAX_EXPERTS: usize = 256;

/// Dynamic shared memory in bytes for `evoserve_sort_mxfp8_bf16`: odd-padded `32 x local_experts`
/// `uint16_t` warp counts (rounded up to an even element count for 4-byte alignment) plus two
/// `int32_t[local_experts]` arrays (`totals` and `starts`).
fn sort_mxfp8_shared_bytes(local_experts: usize) -> usize {
    let stride = if local_experts.is_multiple_of(2) {
        local_experts + 1
    } else {
        local_experts
    };
    let wc_elems = (32 * stride + 1) & !1;
    wc_elems * 2 + 2 * local_experts * 4
}

/// Fused 1-launch PDL routing sort + BF16 -> MXFP8 activation row encoder
/// (`evoserve_sort_mxfp8_bf16`): block 0 sorts the routes while blocks `1..tokens` encode each
/// live activation row in parallel on the SMs the single-block sort otherwise leaves idle.
fn sort_and_mxfp8_bf16(
    routing: &Routing<'_>,
    tile: usize,
    hidden: &Tensor,
    x_codes: &mut Tensor,
    x_scales: &mut Tensor,
) -> Result<Sorted> {
    let (tokens, top) = (routing.ids.len(), routing.ids.width());
    let columns = hidden.width();
    let stride = row_stride(hidden);
    let tiles = max_tiles(tokens * top, routing.held, tile);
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
    let shared = sort_mxfp8_shared_bytes(routing.held);
    let program = compute::module(
        SHARED_EXPERT,
        &[
            ("KERNEL", Value::Text("evoserve_sort_mxfp8_bf16")),
            ("SHARED", Value::from(shared)),
        ],
    )?;
    compute::launch(
        &program,
        Grid::linear(1 + tokens),
        &mut [
            Arg::Read(routing.ids),
            bound(routing.live),
            Arg::Read(hidden),
            Arg::Write(&mut sorted.tile_to_expert),
            Arg::Write(&mut sorted.tile_to_limit),
            Arg::Write(&mut sorted.expanded_to_permuted),
            Arg::Write(&mut sorted.permuted_to_expanded),
            Arg::Write(&mut sorted.permuted_to_token),
            Arg::Write(&mut sorted.padded),
            Arg::Write(&mut sorted.working),
            Arg::Write(x_codes),
            Arg::Write(x_scales),
            Arg::from(tokens),
            Arg::from(top),
            Arg::from(routing.held),
            Arg::from(routing.first),
            Arg::from(tile),
            Arg::from(columns),
            Arg::from(stride),
        ],
    )?;
    Ok(sorted)
}

/// The MXFP8 encoding of the BF16 rows `x` (`moe/shared_expert.cu` or `moe/mxfp8_rows.py`):
/// E4M3 `codes` and row-major UE8M0 `scales` of 32 elements.
fn encode_mxfp8(x: &Tensor, codes: &mut Tensor, scales: &mut Tensor) -> Result<()> {
    let (rows, columns) = (x.len(), x.width());
    let stride = row_stride(x);
    if x.dtype() == DType::Bf16
        && columns.is_multiple_of(MX_BLOCK)
        && stride.is_multiple_of(8)
        && x.strides().last() == Some(&1)
        && codes.strides() == [columns, 1]
        && scales.strides() == [columns / MX_BLOCK, 1]
    {
        let program = compute::module(
            SHARED_EXPERT,
            &[
                ("KERNEL", Value::Text("evoserve_mxfp8_rows_bf16")),
                ("SHARED", Value::from(0)),
            ],
        )?;
        return compute::launch(
            &program,
            Grid::new([rows, columns.div_ceil(2048), 1]),
            &mut [
                Arg::Read(x),
                Arg::Write(codes),
                Arg::Write(scales),
                Arg::from(rows),
                Arg::from(columns),
                Arg::from(stride),
            ],
        );
    }
    let program = compute::module(
        MXFP8_ROWS,
        &[
            ("x_ptr", pointer(x)),
            ("codes_ptr", pointer(codes)),
            ("scales_ptr", pointer(scales)),
            ("rows", I32_ARG),
            ("columns", I32_ARG),
            ("x_stride", I32_ARG),
            ("BLOCKS", Value::from(MXFP8_BLOCKS)),
            ("PDL", Value::Bool(true)),
            ("num_warps", Value::Integer(4)),
        ],
    )?;
    compute::launch(
        &program,
        Grid::new([rows, (columns / MX_BLOCK).div_ceil(MXFP8_BLOCKS), 1]),
        &mut [
            Arg::Read(x),
            Arg::Write(codes),
            Arg::Write(scales),
            Arg::from(rows),
            Arg::from(columns),
            Arg::from(stride),
        ],
    )
}

/// Direct-publish `combine_normed` (`moe/shared_expert.cu`): pushes `shared_out` right after
/// `griddepcontrol.wait` and streams `fed` directly from registers into
/// `AllReduceGatedResidualNorm`'s symmetric buffer (`mode == 1`: Path 1 Lamport `multimem.st`;
/// `mode == 2`: Path 2 BT peer-unicast Stage-1 push with zero local HBM write on remote rows).
fn combine_normed_ar_grn(
    products: &Tensor,
    (expanded, weights, tile_to_expert): (&Tensor, &Tensor, &Tensor),
    (norm, eps): (&Tensor, f32),
    tile: usize,
    pub_cfg: DirectPublish<'_>,
    out: &mut Tensor,
) -> Result<()> {
    let (tokens, top) = (weights.len(), weights.width());
    let hidden = out.width();
    let held = norm.len();
    if !(products.dtype() == DType::Bf16
        && out.dtype() == DType::Bf16
        && pub_cfg.shared_out.dtype() == DType::Bf16
        && weights.dtype() == DType::F32
        && norm.dtype() == DType::F32
        && hidden <= 8192
        && hidden.is_multiple_of(8)
        && top <= 32
        && products.strides() == [hidden, 1]
        && out.strides() == [hidden, 1]
        && pub_cfg.shared_out.strides() == [hidden, 1]
        && norm.strides() == [hidden, 1])
    {
        return Err(Error::new(
            "mxfp4_sparse_experts: combine_normed direct publish requires contiguous BF16/F32 rows (hidden <= 8192, top <= 32)",
        ));
    }

    match pub_cfg.mode {
        2 => {
            let mut bt_buffer = ALL_REDUCE_GATED_RESIDUAL_NORM_BT_BUFFER
                .reserve_with(pub_cfg.axis, collective::Fill::Bits16(0x8000))?
                .ok_or_else(|| {
                    Error::new(
                        "mxfp4_sparse_experts: publish_mode=2 requires ar_grn BT symmetric buffer",
                    )
                })?;
            let region_bytes = bt_buffer.unicast.len();
            let kernel = if hidden <= 2048 {
                "evoserve_combine_normed_bt_w8_bf16"
            } else if hidden <= 4096 {
                "evoserve_combine_normed_bt_w16_bf16"
            } else {
                "evoserve_combine_normed_bt_w16c2_bf16"
            };
            let program = compute::module(
                SHARED_EXPERT,
                &[("KERNEL", Value::Text(kernel)), ("SHARED", Value::from(0))],
            )?;
            collective::launch(
                pub_cfg.axis,
                &program,
                Grid::linear(tokens),
                &mut [
                    Arg::Read(products),
                    Arg::Read(expanded),
                    Arg::Read(weights),
                    Arg::Read(tile_to_expert),
                    Arg::Read(norm),
                    Arg::Read(pub_cfg.shared_out),
                    Arg::Write(out),
                    Arg::Write(&mut bt_buffer.peers),
                    Arg::Read(&bt_buffer.local),
                    Arg::from(region_bytes),
                    Arg::from(tokens),
                    Arg::from(hidden),
                    Arg::from(top),
                    Arg::from(tile),
                    Arg::from(held),
                    Arg::from(eps),
                    Arg::from(bt_buffer.rank),
                    Arg::from(bt_buffer.ranks),
                ],
            )
        }
        other => Err(Error::new(format!(
            "mxfp4_sparse_experts: unsupported publish_mode {other}"
        ))),
    }
}

/// Each token's weighted sum of its held routes' `products`, each route normalized by its
/// expert's row of `norm` first (`moe/shared_expert.cu` or `moe/combine_normed.py`):
/// `expanded` maps a route to its permuted row, `tile_to_expert` a tile of `tile` permuted rows
/// to its held expert.
fn combine_normed(
    products: &Tensor,
    (expanded, weights, tile_to_expert): (&Tensor, &Tensor, &Tensor),
    (norm, eps): (&Tensor, f32),
    tile: usize,
    out: &mut Tensor,
) -> Result<()> {
    let (tokens, top) = (weights.len(), weights.width());
    let hidden = out.width();
    let held = norm.len();
    if products.dtype() == DType::Bf16
        && out.dtype() == DType::Bf16
        && weights.dtype() == DType::F32
        && norm.dtype() == DType::F32
        && hidden <= 8192
        && hidden.is_multiple_of(8)
        && top <= 32
        && products.strides() == [hidden, 1]
        && out.strides() == [hidden, 1]
        && norm.strides() == [hidden, 1]
    {
        let kernel = if hidden <= 2048 {
            "evoserve_combine_normed_w8_bf16"
        } else if hidden <= 4096 {
            "evoserve_combine_normed_w16_bf16"
        } else {
            "evoserve_combine_normed_w16c2_bf16"
        };
        let program = compute::module(
            SHARED_EXPERT,
            &[("KERNEL", Value::Text(kernel)), ("SHARED", Value::from(0))],
        )?;
        return compute::launch(
            &program,
            Grid::linear(tokens),
            &mut [
                Arg::Read(products),
                Arg::Read(expanded),
                Arg::Read(weights),
                Arg::Read(tile_to_expert),
                Arg::Read(norm),
                Arg::Write(out),
                Arg::from(tokens),
                Arg::from(hidden),
                Arg::from(top),
                Arg::from(tile),
                Arg::from(held),
                Arg::from(eps),
            ],
        );
    }
    let block = hidden.next_power_of_two();
    let program = compute::module(
        COMBINE_NORMED,
        &[
            ("products_ptr", pointer(products)),
            ("expanded_ptr", pointer(expanded)),
            ("weights_ptr", pointer(weights)),
            ("tile_to_expert_ptr", pointer(tile_to_expert)),
            ("norm_ptr", pointer(norm)),
            ("out_ptr", pointer(out)),
            ("tokens", I32_ARG),
            ("eps", F32_ARG),
            ("TOP", Value::from(top)),
            ("HIDDEN", Value::from(hidden)),
            ("TILE", Value::from(tile)),
            ("BLOCK", Value::from(block)),
            ("PDL", Value::Bool(true)),
            (
                "num_warps",
                Value::Integer(if block >= 4096 { 16 } else { 8 }),
            ),
        ],
    )?;
    compute::launch(
        &program,
        Grid::linear(tokens),
        &mut [
            Arg::Read(products),
            Arg::Read(expanded),
            Arg::Read(weights),
            Arg::Read(tile_to_expert),
            Arg::Read(norm),
            Arg::Write(out),
            Arg::from(tokens),
            Arg::from(eps),
        ],
    )
}

/// `dequant_fused_moe`: the sort, the weight-only program's gated first product and second
/// product over the sort's tiles, and the combine.
struct DequantExperts;

impl Kernel<DequantFusedMoe> for DequantExperts {
    fn launch(&self, a: DequantFusedMoeArgs<'_>) -> Result<()> {
        const NAME: &str = "dequant_fused_moe";

        require_half(NAME, "hidden", a.hidden)?;
        let (tokens, hidden) = matrix(NAME, "hidden", a.hidden)?;
        let dtype = a.hidden.dtype();
        let [held, gated, _] = stack(NAME, "up_gate", a.up_gate)?;
        let width = gated / 2;

        // Both stacks are one encoding, the element type of their values (`DequantGemm`'s).
        let blocks = (a.block_rows, a.block_columns);
        let packing = Packing::of(NAME, a.up_gate.dtype(), blocks)?;
        if Packing::of(NAME, a.down.dtype(), blocks)? != packing {
            return Err(Error::new(format!(
                "{NAME}: up_gate is {} and down {}; a block's stacks are one encoding",
                a.up_gate.dtype().name(),
                a.down.dtype().name()
            )));
        }
        packing.require(
            NAME,
            ("up_gate", a.up_gate, a.up_gate_scales),
            &[held],
            (2 * width, hidden),
        )?;
        packing.require(
            NAME,
            ("down", a.down, a.down_scales),
            &[held],
            (hidden, width),
        )?;
        match packing {
            Packing::Nvfp4 => {
                require_dense(
                    NAME,
                    "up_gate_scale",
                    a.up_gate_scale,
                    &[2, held],
                    &[DType::F32],
                )?;
                require_dense(NAME, "down_scale", a.down_scale, &[held], &[DType::F32])?;
            }
            Packing::Fp8Blocks { .. } => {
                require_unbound(NAME, "up_gate_scale", a.up_gate_scale)?;
                require_unbound(NAME, "down_scale", a.down_scale)?;
            }
        }

        let routing = Routing {
            ids: a.ids,
            weights: a.weights,
            live: a.live,
            experts: a.experts,
            first: a.first,
            held,
        };
        let top = routing.top(NAME, tokens)?;
        require_dense(NAME, "out", a.out, &[tokens, hidden], &[dtype])?;
        let activation = activation_name(a.activation)?;
        if !activation::gated(a.activation) {
            return Err(Error::new(format!(
                "{NAME}: activation {activation} is not gated"
            )));
        }
        // A step of no rows writes nothing; a token with no routes gets zeros, since the output
        // is written whole.
        if tokens == 0 {
            return Ok(());
        }
        if top == 0 {
            return fill(a.out, 0.0);
        }

        let tile = token_tile(tokens * top, held, &DEQUANT_TILES);
        let sorted = routing.sort(tile)?;
        let products = Products {
            packing,
            activation,
            sorted: &sorted,
            tile,
        };

        // The first product reads the tokens' rows through the sort's map of each permuted row's
        // token; the second reads the gated permuted rows in place.
        let mut gated = Tensor::temporary(&[sorted.rows, width], dtype);
        products.launch(
            (a.hidden, (a.up_gate, a.up_gate_scales, a.up_gate_scale)),
            (true, width, hidden),
            &mut gated,
        )?;
        let mut routes = Tensor::temporary(&[sorted.rows, hidden], dtype);
        products.launch(
            (&gated, (a.down, a.down_scales, a.down_scale)),
            (false, hidden, width),
            &mut routes,
        )?;
        drop(gated);

        combine(&routes, &sorted.expanded_to_permuted, a.weights, a.out)
    }
}

/// The weight-only program's launches over one step's sorted tiles.
struct Products<'a> {
    packing: Packing,
    activation: &'static str,
    sorted: &'a Sorted,
    tile: usize,
}

impl Products<'_> {
    /// One product: `out` (`[permuted rows, n]`) of the rows of `x` against the stack `values`
    /// with its block `scales` and tensor `scale`, over `k` elements, gated (the first product,
    /// whose stack holds `2 · n` rows an expert and whose rows are gathered by token) or not.
    fn launch(
        &self,
        (x, (values, scales, scale)): (&Tensor, (&Tensor, &Tensor, &Tensor)),
        (gated, n, k): (bool, usize, usize),
        out: &mut Tensor,
    ) -> Result<()> {
        let Sorted {
            rows,
            tile_to_expert,
            tile_to_limit,
            permuted_to_token,
            working,
            ..
        } = self.sorted;
        let held = values.shape()[0];
        let (_, warps, stages) = dequant_tile(self.tile);
        let (block_k, block_rows) = self.packing.step();
        let constants: [Constant; 22] = [
            ("x_ptr", pointer(x)),
            ("values_ptr", pointer(values)),
            ("scales_ptr", self.packing.scales_pointer()),
            ("tensor_scales_ptr", F32_PTR_UNALIGNED),
            ("tile_to_expert_ptr", pointer(tile_to_expert)),
            ("tile_to_limit_ptr", pointer(tile_to_limit)),
            ("permuted_to_token_ptr", pointer(permuted_to_token)),
            ("working_ptr", pointer(working)),
            ("out_ptr", pointer(out)),
            ("width", extent(n)),
            ("k", extent(k)),
            ("held", I32_ARG),
            ("x_row_stride", extent(row_stride(x))),
            ("PACKING", Value::Text(self.packing.name())),
            ("GATED", Value::Bool(gated)),
            ("ACTIVATION", Value::Text(self.activation)),
            ("BLOCK_M", Value::from(self.tile)),
            ("BLOCK_N", Value::from(DEQUANT_BLOCK_N)),
            ("BLOCK_K", Value::from(block_k)),
            ("BLOCK_ROWS", Value::from(block_rows)),
            ("num_warps", Value::Integer(warps)),
            ("num_stages", Value::Integer(stages)),
        ];
        let program = compute::module(DEQUANT_EXPERTS, &constants)?;
        let x_stride = row_stride(x);
        compute::launch(
            &program,
            Grid::new([rows / self.tile, n.div_ceil(DEQUANT_BLOCK_N), 1]),
            &mut [
                Arg::Read(x),
                Arg::Read(values),
                Arg::Read(scales),
                bound(scale),
                Arg::Read(tile_to_expert),
                Arg::Read(tile_to_limit),
                Arg::Read(permuted_to_token),
                Arg::Read(working),
                Arg::Write(out),
                Arg::from(n),
                Arg::from(k),
                Arg::from(held),
                Arg::from(x_stride),
            ],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::{mxfp4_cluster, mxfp4_token_tile, sort_mxfp8_shared_bytes};

    #[test]
    fn sort_mxfp8_shared_memory_stays_aligned_and_within_default_smem() {
        assert_eq!(sort_mxfp8_shared_bytes(1), 64 + 8);
        assert_eq!(sort_mxfp8_shared_bytes(32), 32 * 33 * 2 + 2 * 32 * 4);
        assert_eq!(sort_mxfp8_shared_bytes(256), 32 * 257 * 2 + 2 * 256 * 4);
        for held in [1, 7, 16, 32, 33, 64, 128, 255, 256] {
            let bytes = sort_mxfp8_shared_bytes(held);
            assert_eq!(bytes % 4, 0, "held={held} bytes={bytes}");
            assert!(bytes <= 48 * 1024, "held={held} bytes={bytes}");
        }
    }

    #[test]
    fn mxfp4_tactic_tracks_global_expert_density_and_cluster_divisibility() {
        // 256 global experts, top-8 (Ergo TEP8 verify batches: T = 9, 72, 144, 288, 576, 1024, 2048).
        let cases = [
            (9 * 8, 256, true, 8, (1, 1)),
            (72 * 8, 256, true, 16, (2, 1)),
            (144 * 8, 256, true, 16, (2, 1)),
            (288 * 8, 256, true, 32, (2, 1)),
            (576 * 8, 256, true, 32, (2, 1)),
            (1024 * 8, 256, true, 64, (2, 1)),
            (2048 * 8, 256, true, 128, (2, 1)),
        ];
        for (routes, experts, can_cluster, want_tile, want_cluster) in cases {
            let tile = mxfp4_token_tile(routes, experts, can_cluster);
            assert_eq!(tile, want_tile, "routes={routes} experts={experts}");
            assert_eq!(
                mxfp4_cluster(tile, can_cluster),
                want_cluster,
                "tile={tile} can_cluster={can_cluster}"
            );
        }
        // Narrow stacks not divisible by 256 stay on 1-CTA cubins capped at tile=32.
        assert_eq!(mxfp4_token_tile(2048 * 8, 256, false), 32);
        assert_eq!(mxfp4_cluster(32, false), (1, 1));
    }
}
