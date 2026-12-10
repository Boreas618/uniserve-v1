//! Quantization, block-scaled MXFP8 and BF16 linear projections, and bounded SwiGLU kernels.

use hlse::compute::{self, Arg, Grid, Source, Value, collective};
use hlse::kernel::Kernel;
use hlse::mesh::Axis;
use hlse::tensor::{DType, Tensor};
use hlse::{Error, Result, register};

use super::hyper::lamport_rings;
use super::{HC_ROPE_QUANT_SM100, Param, device_sms, is_sm10x, launch, warps};

/// Self-authored Blackwell `sm_100a` native CUDA `tcgen05` MXFP8 dense/grouped linear library
/// (host-encoded TMA descriptors, double-buffered TMEM, vectorized PDL split-K reduction).
const BLOCK_LINEAR_SM100: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("block_linear_sm100_build.py", "block_linear_sm100_build.py"),
        hlse::kernel_file!("block_linear_sm100.cu", "block_linear_sm100.cu"),
        hlse::kernel_file!("device_state.cuh", "device_state.cuh"),
        // The Lamport data ring's layout, which op 6 stores into.
        hlse::kernel_file!("lamport_rings.cuh", "lamport_rings.cuh"),
    ],
    module: "block_linear_sm100_build",
};

operator! {
    /// Quantizes `x` `[rows, width]` BF16 per 32 channels to E4M3 `codes` `[rows, width]` and
    /// E8M0 exponent `scales` `[rows, width / 32]` E8M0.
    Quantize, QuantizeArgs = "quantize" {
        x: read,
        codes: write,
        scales: write,
    }
}

struct QuantizeKernel;

impl Kernel<Quantize> for QuantizeKernel {
    fn launch(&self, a: QuantizeArgs<'_>) -> Result<()> {
        let (rows, width) = (a.x.len(), a.x.width());
        if rows == 0 {
            return Ok(());
        }

        let scales_shape = a.scales.shape();
        let swizzle_scales = scales_shape.len() == 1;
        if swizzle_scales {
            let expected = rows.next_multiple_of(128) * (width / 32).next_multiple_of(4);
            if !width.is_multiple_of(32)
                || scales_shape[0] != expected
                || a.scales.dtype() != DType::E8m0
            {
                return Err(Error::new(format!(
                    "quantize pre-swizzled 1D scales mismatch: got {:?} ({}), expected [{expected}] (u8)",
                    scales_shape,
                    a.scales.dtype().name()
                )));
            }
            if !is_sm10x()? || a.x.dtype() != DType::Bf16 {
                return Err(Error::new(
                    "quantize pre-swizzled 1D scales require sm_100+ bf16 input",
                ));
            }
        }

        if is_sm10x()? && width.is_multiple_of(32) && a.x.dtype() == DType::Bf16 {
            let n_u4 = rows * (width / 8);
            let module = compute::module(
                HC_ROPE_QUANT_SM100,
                &[
                    ("kernel", Value::Text("quantize_sm100")),
                    ("swizzle_scales", Value::Bool(swizzle_scales)),
                ],
            )?;
            let mut args = vec![
                Arg::Read(a.x),
                Arg::Write(a.codes),
                Arg::Write(a.scales),
                Arg::from(rows),
                Arg::from(width),
            ];
            return compute::launch(&module, Grid::linear(n_u4.div_ceil(256)), &mut args);
        }

        launch(
            "quantize",
            vec![
                Param::Read("x_ptr", a.x),
                Param::Write("codes_ptr", a.codes),
                Param::Write("scales_ptr", a.scales),
                Param::Int("rows", rows),
                Param::Int("width", width),
            ],
            &[("BLOCK", Value::Integer(1024)), warps(4)],
            [rows, width.div_ceil(1024), 1],
        )
    }
}

operator! {
    /// `out[:, g] = codes[:, g] · weight[g]ᵀ` for each of `groups` groups over pre-quantized
    /// E4M3 activations `(codes, a_scale)` and E4M3 block-scaled `weight` (`scale` per 32 × 32).
    BlockLinear, BlockLinearArgs = "block_linear" {
        codes: read,
        a_scale: read,
        weight: read,
        scale: read,
        groups: integer,
        /// 1 when the caller's next launch on the stream holds no tensor memory: the small-batch
        /// cluster split-K product (`op=13`), which holds tensor memory, then releases its
        /// dependents right after its dependency wait rather than after freeing that memory, so
        /// they become resident and load their weights while it runs. 0 otherwise.
        release: integer,
        out: write,
    }
}

struct BlockLinearKernel;

/// The fewest channels of the depth one program of a split product sums.
const LINEAR_CHUNK: usize = 512;

/// The weight rows of one program of [`BlockLinear`] at a decode: the product's first operand.
const LINEAR_COLUMNS: usize = 128;

/// Integer fields of `hlse_block_linear_call` shared across all `BLOCK_LINEAR_SM100` ops.
struct Sm100LinearParams {
    rows: usize,
    columns: usize,
    depth: usize,
    a_pitch: usize,
    s_pitch: usize,
    out_pitch: usize,
    groups: usize,
    splits: usize,
    chunk_k: usize,
    bm: usize,
    grid_blocks: usize,
    op: i64,
    release: usize,
}

impl Sm100LinearParams {
    fn push_to(&self, args: &mut Vec<Arg<'_>>) {
        args.extend([
            Arg::from(self.rows),
            Arg::from(self.columns),
            Arg::from(self.depth),
            Arg::from(self.a_pitch),
            Arg::from(self.s_pitch),
            Arg::from(self.out_pitch),
            Arg::from(self.groups),
            Arg::from(self.splits),
            Arg::from(self.chunk_k),
            Arg::from(self.bm),
            Arg::from(self.grid_blocks),
            Arg::from(self.op),
            Arg::from(self.release),
        ]);
    }
}

fn launch_block_linear_sm100(
    a: BlockLinearArgs<'_>,
    partial: Option<&mut Tensor>,
    params: Sm100LinearParams,
) -> Result<()> {
    let module = compute::module(BLOCK_LINEAR_SM100, &[])?;
    let mut args = vec![
        Arg::Read(a.codes),
        Arg::Read(a.a_scale),
        Arg::Read(a.weight),
        Arg::Read(a.scale),
        Arg::Write(&mut *a.out),
        Arg::from(0i64),
        match partial {
            Some(p) => Arg::Write(p),
            None => Arg::from(0i64),
        },
    ];
    params.push_to(&mut args);
    compute::launch(&module, Grid::linear(1), &mut args)
}

fn validate_sm100_scale_pitch(
    a_scale: &Tensor,
    rows: usize,
    a_pitch: usize,
) -> Result<(bool, usize)> {
    let a_scale_swizzled = a_scale.shape().len() == 1;
    let s_pitch = if a_scale_swizzled {
        let k_sf = a_pitch / 32;
        let expected = rows.next_multiple_of(128) * k_sf.next_multiple_of(4);
        if a_scale.shape()[0] != expected {
            return Err(Error::new(format!(
                "block_linear pre-swizzled 1D a_scale mismatch: got {:?}, expected [{expected}]",
                a_scale.shape()
            )));
        }
        k_sf / 4
    } else {
        a_scale.width()
    };
    Ok((a_scale_swizzled, s_pitch))
}

/// Chooses the `cluster=(1,1,4)` DSMEM split-K=4 tile height (`op=7`), capped at `<= 28` clusters
/// so 1-CTA/SM clusters never spill into a 2nd GPC wave or starve concurrent overlap work.
fn select_sm100_c4_bm(rows: usize, columns: usize, depth: usize, sms: usize) -> Option<usize> {
    if !(17..=256).contains(&rows)
        || depth < 1536
        || !depth.is_multiple_of(512)
        || columns < 1024
        || !columns.is_multiple_of(128)
    {
        return None;
    }
    let n_tiles = columns / 128;
    let max_c4_clusters = (sms / 4).min(28);
    if depth > 2048 {
        let bm = if rows <= 64 {
            32
        } else if rows <= 128 {
            64
        } else {
            128
        };
        (n_tiles * rows.div_ceil(bm) <= max_c4_clusters).then_some(bm)
    } else if rows <= 128 {
        let bm = if rows <= 32 {
            32
        } else if rows <= 64 {
            64
        } else {
            128
        };
        (rows <= bm && n_tiles <= max_c4_clusters).then_some(bm)
    } else {
        None
    }
}

/// Selects `(bm, splits_req)` for general `BLOCK_LINEAR_SM100` `tcgen05` (`op=0/4`).
fn select_sm100_tcgen05_schedule(
    groups: usize,
    rows: usize,
    columns: usize,
    depth: usize,
    a_scale_swizzled: bool,
    sms: usize,
) -> (usize, usize) {
    if rows <= 16 && !a_scale_swizzled {
        // Keep small-batch (`rows <= 16`) 2D dispatch identical to protect BS=1..4 latency.
        let bm = if rows <= 8 { 8usize } else { 16usize };
        let base_tiles = groups * (columns / 128) * rows.div_ceil(bm);
        let max_sp = (depth / 512).max(1);
        let target_ctas = if groups > 1 { sms } else { 2 * sms };
        let raw_sp = target_ctas / base_tiles.max(1);
        let sp = if base_tiles >= sms {
            1
        } else if raw_sp >= 8 && max_sp >= 8 {
            8
        } else if raw_sp >= 4 && max_sp >= 4 {
            4
        } else if raw_sp >= 2 && max_sp >= 2 {
            2
        } else {
            1
        };
        return (bm, sp);
    }

    // High-BS physical tile & single-wave exact-divisor split-K chooser:
    // prefers BM=128 (halving W L2 traffic and eliminating 2-CTA wave imbalance) and
    // single-pass (`splits=1`, 0 partials) on shallow-K projections (`depth <= 2048`).
    let mut bm = if rows <= 32 {
        32usize
    } else if rows <= 80 {
        64usize
    } else {
        128usize
    };
    let n_tiles = groups * (columns / 128);
    if depth <= 2048 {
        if bm == 128
            && rows > 64
            && (n_tiles * rows.div_ceil(128) < 64 || rows <= 192)
            && n_tiles * rows.div_ceil(64) <= sms
        {
            bm = 64;
        }
        if bm == 64
            && rows > 32
            && n_tiles * rows.div_ceil(64) <= 64
            && n_tiles * rows.div_ceil(32) <= sms
        {
            bm = 32;
        }
    }
    let base_tiles = n_tiles * rows.div_ceil(bm);
    let k_slabs = depth / 128;
    // No split from 64 tiles (or 40 at shallow depth and 48 rows): bounds fitted on
    // the 128K Pareto points; no general rule is derived. Below them the split fills
    // the SMs: at most `sms / tiles`, keeping 4 k-slabs a split, up to 10.
    let sp = if base_tiles >= 64 || (depth <= 2048 && base_tiles >= 40 && rows >= 48) {
        1usize
    } else {
        let max_sp = (sms / base_tiles.max(1)).min(k_slabs / 4).min(10);
        if max_sp <= 1 {
            1usize
        } else {
            (2..=max_sp)
                .rev()
                .find(|&s| k_slabs.is_multiple_of(s))
                .unwrap_or(max_sp)
        }
    };
    (bm, sp)
}

fn dispatch_sm100_block_linear(
    a: BlockLinearArgs<'_>,
    rows: usize,
    columns: usize,
    depth: usize,
    sms: usize,
) -> Result<()> {
    let a_pitch = a.codes.width();
    let out_pitch = a.out.width();
    let release = a.release;
    let (a_scale_swizzled, s_pitch) = validate_sm100_scale_pitch(a.a_scale, rows, a_pitch)?;

    // Small-batch (`rows <= 16`, BS=1..4) shallow-K (`depth <= 2048`: `wq_b`, `wo_b`,
    // `indexer.wq_b`): zero-TMEM 0-reuse single-launch `CpAsyncMxFp8WarpSplitK` (`op=3`).
    if a.groups == 1
        && rows <= 16
        && !a_scale_swizzled
        && depth <= 2048
        && depth.is_multiple_of(256)
        && a_pitch.is_multiple_of(16)
        && s_pitch.is_multiple_of(4)
    {
        return launch_block_linear_sm100(
            a,
            None,
            Sm100LinearParams {
                rows,
                columns,
                depth,
                a_pitch,
                s_pitch,
                out_pitch,
                groups: 1,
                splits: 1,
                chunk_k: depth,
                bm: if rows <= 8 { 8 } else { 16 },
                grid_blocks: 0,
                op: 3,
                release,
            },
        );
    }

    // Small-batch (`rows <= 16`, BS=1..4) deep-K (`depth % 1024 == 0`, e.g. `wq_kv`, `dspark.wkv`):
    // single-kernel full-PDL `cluster=(1,1,8)` DSMEM split-K=8 `tcgen05` (`op=13`).
    if a.groups == 1
        && rows <= 16
        && !a_scale_swizzled
        && depth >= 1024
        && depth.is_multiple_of(1024)
        && a_pitch.is_multiple_of(128)
        && (columns / 128) * 8 <= sms
    {
        return launch_block_linear_sm100(
            a,
            None,
            Sm100LinearParams {
                rows,
                columns,
                depth,
                a_pitch,
                s_pitch,
                out_pitch,
                groups: 1,
                splits: 8,
                chunk_k: depth / 8,
                bm: if rows <= 8 { 8 } else { 16 },
                grid_blocks: 0,
                op: 13,
                release,
            },
        );
    }

    // Mid/High-BS single-kernel full-PDL `cluster=(1,1,4)` DSMEM split-K=4 `tcgen05` (`op=7`).
    if a.groups == 1
        && let Some(bm) = select_sm100_c4_bm(rows, columns, depth, sms)
    {
        return launch_block_linear_sm100(
            a,
            None,
            Sm100LinearParams {
                rows,
                columns,
                depth,
                a_pitch,
                s_pitch,
                out_pitch,
                groups: 1,
                splits: 4,
                chunk_k: depth / 4,
                bm,
                grid_blocks: usize::from(a_scale_swizzled),
                op: 7,
                release,
            },
        );
    }

    let (bm, splits_req) =
        select_sm100_tcgen05_schedule(a.groups, rows, columns, depth, a_scale_swizzled, sms);
    let base_tiles = a.groups * (columns / 128) * rows.div_ceil(bm);
    let chunk_k = match splits_req {
        1 => depth,
        _ => depth.div_ceil(splits_req).div_ceil(128) * 128,
    };
    let splits = depth.div_ceil(chunk_k);
    let grid_blocks = (base_tiles * splits).clamp(1, (if bm >= 64 { 2 } else { 3 }) * sms);
    let mut partial =
        (splits > 1).then(|| Tensor::temporary(&[splits, rows * out_pitch], DType::F32));
    let op = if a_scale_swizzled { 4 } else { 0 };
    let groups = a.groups;
    launch_block_linear_sm100(
        a,
        partial.as_mut(),
        Sm100LinearParams {
            rows,
            columns,
            depth,
            a_pitch,
            s_pitch,
            out_pitch,
            groups,
            splits,
            chunk_k,
            bm,
            grid_blocks,
            op,
            release,
        },
    )
}

/// Measured GB200 `sm_100a` Triton MXFP8 `(tile, block_n, block_k, warps, stages, splits)`.
fn select_triton_block_linear_tile(
    groups: usize,
    rows: usize,
    columns: usize,
    depth: usize,
) -> (usize, usize, usize, i64, i64, usize) {
    if groups > 1 {
        match rows {
            0..=16 => (16, LINEAR_COLUMNS, 256, 4, 3, 0),
            17..=32 => (32, LINEAR_COLUMNS, 256, 4, 3, 0),
            _ => (64, LINEAR_COLUMNS, 256, 4, 3, 4),
        }
    } else if depth <= 640 && columns >= 2048 {
        let (tile, block_n, warp_count) = match rows {
            0..=16 => (16, LINEAR_COLUMNS, 4),
            17..=192 => (64, LINEAR_COLUMNS, 4),
            193..=512 => (128, LINEAR_COLUMNS, 4),
            _ => (128, 2 * LINEAR_COLUMNS, 8),
        };
        (tile, block_n, 128, warp_count, 3, 1)
    } else if depth <= 1280 && columns >= 2048 {
        let (tile, block_k, warp_count, stages) = match rows {
            0..=16 => (16, 256, 4, 3),
            17..=128 => (64, 256, 4, 4),
            129..=256 => (128, 256, 8, 4),
            _ => (128, 128, 4, 3),
        };
        (tile, LINEAR_COLUMNS, block_k, warp_count, stages, 1)
    } else if depth >= 2560 && columns <= 2048 {
        match rows {
            0..=16 => (16, LINEAR_COLUMNS, 256, 4, 3, 0),
            17..=32 => (32, LINEAR_COLUMNS, 256, 4, 3, 0),
            33..=256 => (64, LINEAR_COLUMNS, 256, 8, 3, 4),
            257..=512 => (
                128,
                LINEAR_COLUMNS,
                256,
                8,
                3,
                if columns >= 1536 { 2 } else { 4 },
            ),
            _ => (
                128,
                LINEAR_COLUMNS,
                256,
                8,
                3,
                if columns >= 1536 { 1 } else { 2 },
            ),
        }
    } else {
        let (tile, block_n, block_k, warp_count, stages) = match rows {
            0..=16 => (16, LINEAR_COLUMNS, 256, 4, 3),
            17..=32 => (32, LINEAR_COLUMNS, 256, 4, 3),
            33..=64 => (64, LINEAR_COLUMNS, 256, 4, 4),
            65..=255 => (128, LINEAR_COLUMNS, 256, 8, 4),
            _ if columns >= 16384 => (128, 2 * LINEAR_COLUMNS, 256, 8, 3),
            _ => (128, LINEAR_COLUMNS, 128, 4, 4),
        };
        (tile, block_n, block_k, warp_count, stages, 0)
    }
}

fn launch_triton_block_linear(
    a: BlockLinearArgs<'_>,
    rows: usize,
    columns: usize,
    depth: usize,
    sms: usize,
) -> Result<()> {
    let (tile, block_n, block_k, warp_count, stages, splits) =
        select_triton_block_linear_tile(a.groups, rows, columns, depth);
    let splits = match splits {
        0 => {
            let programs = columns.div_ceil(block_n) * rows.div_ceil(tile) * a.groups;
            (2 * sms)
                .div_ceil(programs)
                .clamp(1, (depth / LINEAR_CHUNK).max(1))
        }
        explicit => explicit.clamp(1, (depth / LINEAR_CHUNK).max(1)),
    };
    let chunk = match splits {
        1 => depth,
        _ => depth.div_ceil(splits).div_ceil(block_k) * block_k,
    };
    let splits = depth.div_ceil(chunk);

    let (a_pitch, s_pitch, out_pitch) = (a.codes.width(), a.a_scale.width(), a.out.width());
    let count = rows * a.groups * columns;
    let mut partial = (splits > 1).then(|| Tensor::temporary(&[splits, count], DType::F32));
    let target = match partial.as_mut() {
        Some(partial) => Param::Write("out_ptr", partial),
        None => Param::Write("out_ptr", &mut *a.out),
    };
    launch(
        "block_linear",
        vec![
            Param::Read("codes_ptr", a.codes),
            Param::Read("a_scale_ptr", a.a_scale),
            Param::Read("w_ptr", a.weight),
            Param::Read("s_ptr", a.scale),
            target,
            Param::Int("rows", rows),
            Param::Int("columns", columns),
            Param::Int("depth", depth),
            Param::Int("a_pitch", a_pitch),
            Param::Int("s_pitch", s_pitch),
            Param::Int("out_pitch", out_pitch),
            Param::Int("chunk", chunk),
            Param::Int("groups", a.groups),
        ],
        &[
            ("BLOCK_M", Value::from(tile)),
            ("BLOCK_N", Value::from(block_n)),
            ("BLOCK_K", Value::from(block_k)),
            ("SPLIT", Value::Bool(splits > 1)),
            warps(warp_count),
            ("num_stages", Value::Integer(stages)),
        ],
        [
            columns.div_ceil(block_n),
            rows.div_ceil(tile),
            a.groups * splits,
        ],
    )?;

    let Some(partial) = partial else {
        return Ok(());
    };
    launch(
        "linear_sum",
        vec![
            Param::Read("partial_ptr", &partial),
            Param::Write("out_ptr", a.out),
            Param::Int("count", count),
            Param::Int("splits", splits),
        ],
        &[("BLOCK", Value::Integer(1024)), warps(4)],
        [count.div_ceil(1024), 1, 1],
    )
}

impl Kernel<BlockLinear> for BlockLinearKernel {
    fn launch(&self, a: BlockLinearArgs<'_>) -> Result<()> {
        let rows = a.codes.len();
        let (columns, depth) = (a.weight.len() / a.groups, a.codes.width() / a.groups);
        if rows == 0 {
            return Ok(());
        }
        if a.weight.dtype() != DType::Fp8
            || a.weight.width() != depth
            || depth % 32 != 0
            || a.out.width() != a.groups * columns
        {
            return Err(Error::new(format!(
                "block_linear of {:?} over {} groups of {:?} ({:?}) into {:?}",
                a.codes.shape(),
                a.groups,
                a.weight.shape(),
                a.weight.dtype(),
                a.out.shape()
            )));
        }

        let sms = device_sms()?;
        let w_scale_block_n =
            if columns.is_multiple_of(32) && a.scale.len() == a.groups * (columns / 32) {
                32usize
            } else {
                0usize
            };
        if is_sm10x()?
            && w_scale_block_n == 32
            && columns.is_multiple_of(128)
            && depth.is_multiple_of(128)
            && a.out.dtype() == DType::Bf16
            && a.codes.dtype() == DType::Fp8
            && a.a_scale.dtype() == DType::E8m0
            && a.scale.dtype() == DType::E8m0
        {
            return dispatch_sm100_block_linear(a, rows, columns, depth, sms);
        }

        launch_triton_block_linear(a, rows, columns, depth, sms)
    }
}

operator! {
    /// Fused grouped MXFP8 linear + BF16 rounding + per-32 MXFP8 quantization (`wo_a -> wo_b`):
    /// runs `block_linear_tcgen05_sm100` in split-K mode (`splits >= 2`) followed by
    /// `linear_sum_quant_sm100`, eliminating the `[rows, groups * columns]` BF16 round-trip and
    /// standalone `quantize` launch (bit-exact with `block_linear -> BF16 -> quantize`).
    BlockLinearQuant, BlockLinearQuantArgs = "block_linear_quant_sm100" {
        codes: read,
        a_scale: read,
        weight: read,
        scale: read,
        groups: integer,
        out_codes: write,
        out_scales: write,
    }
}

struct BlockLinearQuantKernel;

fn launch_block_linear_quant_sm100(
    a: BlockLinearQuantArgs<'_>,
    partial: Option<&mut Tensor>,
    params: Sm100LinearParams,
) -> Result<()> {
    let module = compute::module(BLOCK_LINEAR_SM100, &[])?;
    let mut args = vec![
        Arg::Read(a.codes),
        Arg::Read(a.a_scale),
        Arg::Read(a.weight),
        Arg::Read(a.scale),
        Arg::Write(a.out_codes),
        Arg::Write(a.out_scales),
        match partial {
            Some(p) => Arg::Write(p),
            None => Arg::from(0i64),
        },
    ];
    params.push_to(&mut args);
    compute::launch(&module, Grid::linear(1), &mut args)
}

fn select_block_linear_quant_schedule(
    groups: usize,
    rows: usize,
    columns: usize,
    depth: usize,
    sms: usize,
) -> (usize, usize, usize, usize) {
    let bm = if rows <= 8 {
        8usize
    } else if rows <= 16 {
        16usize
    } else if rows <= 32 {
        32usize
    } else if rows <= 80 {
        64usize
    } else {
        128usize
    };
    let base_tiles = groups * (columns / 128) * rows.div_ceil(bm);
    // Cap `max_sp` at 8: `splits=8` beats `splits=16` by `-2.02 us` at `rows=64` (`BS=16`) and
    // halves FP32 partial traffic at `rows <= 64`. At `bm = 128` (`rows > 80`, BS=32/64 and
    // prefill), target `1` wave (`sms` CTAs) while halving weight TMA and removing Wave 2.
    let max_sp = (depth / 256).clamp(1, 8);
    let target_ctas = if bm >= 128 { sms } else { 2 * sms };
    let raw_sp = target_ctas / base_tiles.max(1);
    let splits_req = if base_tiles >= sms {
        1usize
    } else if raw_sp >= 8 && max_sp >= 8 {
        8usize
    } else if raw_sp >= 4 && max_sp >= 4 {
        4usize
    } else if raw_sp >= 2 && max_sp >= 2 {
        2usize
    } else {
        1usize
    };
    let chunk_k = match splits_req {
        1 => depth,
        _ => depth.div_ceil(splits_req).div_ceil(128) * 128,
    };
    let splits = depth.div_ceil(chunk_k);
    let max_ctas = if bm >= 128 {
        sms
    } else if bm >= 64 {
        2 * sms
    } else {
        3 * sms
    };
    let grid_blocks = (base_tiles * splits).clamp(1, max_ctas);
    (bm, splits, chunk_k, grid_blocks)
}

impl Kernel<BlockLinearQuant> for BlockLinearQuantKernel {
    fn launch(&self, a: BlockLinearQuantArgs<'_>) -> Result<()> {
        let rows = a.codes.len();
        let (columns, depth) = (a.weight.len() / a.groups, a.codes.width() / a.groups);
        if rows == 0 {
            return Ok(());
        }
        let out_pitch = a.out_codes.width();
        let out_scales_shape = a.out_scales.shape();
        let swizzle_scales = out_scales_shape.len() == 1;
        if swizzle_scales {
            let expected = rows.next_multiple_of(128) * (out_pitch / 32).next_multiple_of(4);
            if out_scales_shape[0] != expected || a.out_scales.dtype() != DType::E8m0 {
                return Err(Error::new(format!(
                    "block_linear_quant_sm100 pre-swizzled 1D out_scales mismatch: got {:?} ({}), expected [{expected}] (u8)",
                    out_scales_shape,
                    a.out_scales.dtype().name()
                )));
            }
        }
        if !is_sm10x()? {
            if swizzle_scales {
                return Err(Error::new(
                    "block_linear_quant_sm100 pre-swizzled 1D scales require sm_100+",
                ));
            }
            let mut tmp = Tensor::temporary(&[rows, a.groups * columns], DType::Bf16);
            BlockLinearKernel.launch(BlockLinearArgs {
                codes: a.codes,
                a_scale: a.a_scale,
                weight: a.weight,
                scale: a.scale,
                groups: a.groups,
                release: 0,
                out: &mut tmp,
            })?;
            return QuantizeKernel.launch(QuantizeArgs {
                x: &tmp,
                codes: a.out_codes,
                scales: a.out_scales,
            });
        }

        let a_pitch = a.codes.width();
        let s_pitch = a.a_scale.width();
        let groups = a.groups;
        // Small-batch (`rows <= 16`, BS=1..4) grouped `wo_a` (`op=5`): zero-TMEM WarpSplitK.
        if rows <= 16
            && !swizzle_scales
            && depth.is_multiple_of(512)
            && columns.is_multiple_of(32)
            && a_pitch.is_multiple_of(16)
            && s_pitch.is_multiple_of(4)
        {
            return launch_block_linear_quant_sm100(
                a,
                None,
                Sm100LinearParams {
                    rows,
                    columns,
                    depth,
                    a_pitch,
                    s_pitch,
                    out_pitch,
                    groups,
                    splits: 1,
                    chunk_k: depth,
                    bm: if rows <= 8 { 8 } else { 16 },
                    grid_blocks: 0,
                    op: 5,
                    release: 0,
                },
            );
        }

        let sms = device_sms()?;
        let (bm, splits, chunk_k, grid_blocks) =
            select_block_linear_quant_schedule(groups, rows, columns, depth, sms);
        let mut partial =
            (splits > 1).then(|| Tensor::temporary(&[splits, rows * out_pitch], DType::F32));
        launch_block_linear_quant_sm100(
            a,
            partial.as_mut(),
            Sm100LinearParams {
                rows,
                columns,
                depth,
                a_pitch,
                s_pitch,
                out_pitch,
                groups,
                splits,
                chunk_k,
                bm,
                grid_blocks,
                op: if swizzle_scales { 2 } else { 1 },
                release: 0,
            },
        )
    }
}

operator! {
    /// Dense BF16 product `out = x · weightᵀ` accumulated and written in FP32 without
    /// intermediate BF16 rounding (used for `gate`, `compressor`, row-parallel `wo_b`, and `head`).
    Bf16Linear, Bf16LinearArgs = "bf16_linear" {
        x: read,
        weight: read,
        out: write,
    }
}

struct Bf16LinearKernel;

impl Kernel<Bf16Linear> for Bf16LinearKernel {
    fn launch(&self, a: Bf16LinearArgs<'_>) -> Result<()> {
        let (rows, columns, depth) = (a.x.len(), a.weight.len(), a.x.width());
        if rows == 0 {
            return Ok(());
        }
        // Measured GB200 sm_100a BF16->FP32 configurations for `wo_b` (shallow), `gate`/
        // `compressor` (narrow deep), and `head` (wide vocab, single-pass).
        let (tile, block_n, block_k, warp_count, stages, splits) = if depth <= 512 {
            match rows {
                0..=16 => (16, 32, 64, 4, 4, 1),
                17..=64 => (64, 64, 64, 8, 4, 1),
                65..=256 => (64, 64, 64, 4, 3, 1),
                _ => (128, 128, 64, 4, 3, 1),
            }
        } else if columns >= 8192 {
            match rows {
                0..=16 => (16, 128, 128, 4, 3, 1),
                17..=64 => (64, 128, 64, 4, 4, 1),
                65..=512 => (128, 256, 64, 8, 4, 1),
                _ => (128, 128, 64, 4, 3, 1),
            }
        } else if columns <= 1024 && depth >= 2048 {
            match rows {
                0..=16 => (16, 32, 128, 4, 3, 4),
                17..=256 => (64, 64, 128, 8, 3, 4),
                _ => (64, 128, 128, 4, 3, 4),
            }
        } else {
            let block_n = 64;
            let (tile, block_k, warp_count, stages) = match rows {
                0..=16 => (16, 128, 4, 3),
                17..=64 => (32, 128, 4, 3),
                65..=255 => (64, 128, 4, 3),
                _ => (128, 128, 8, 3),
            };
            let sms = device_sms()?;
            let programs = columns.div_ceil(block_n) * rows.div_ceil(tile);
            let auto_splits = (2 * sms)
                .div_ceil(programs)
                .clamp(1, (depth / LINEAR_CHUNK).max(1));
            (tile, block_n, block_k, warp_count, stages, auto_splits)
        };
        let splits = splits.clamp(1, (depth / LINEAR_CHUNK).max(1));
        let chunk = match splits {
            1 => depth,
            _ => depth.div_ceil(splits).div_ceil(block_k) * block_k,
        };
        let splits = depth.div_ceil(chunk);
        let count = rows * columns;
        let mut partial = match splits {
            1 => None,
            _ => Some(Tensor::temporary(&[splits, count], DType::F32)),
        };
        let target = match partial.as_mut() {
            Some(partial) => Param::Write("out_ptr", partial),
            None => Param::Write("out_ptr", &mut *a.out),
        };

        launch(
            "bf16_linear",
            vec![
                Param::Read("x_ptr", a.x),
                Param::Read("w_ptr", a.weight),
                target,
                Param::Int("rows", rows),
                Param::Int("columns", columns),
                Param::Int("depth", depth),
                Param::Int("chunk", chunk),
            ],
            &[
                ("BLOCK_M", Value::from(tile)),
                ("BLOCK_N", Value::from(block_n)),
                ("BLOCK_K", Value::from(block_k)),
                ("SPLIT", Value::Bool(splits > 1)),
                warps(warp_count),
                ("num_stages", Value::Integer(stages)),
            ],
            [columns.div_ceil(block_n), rows.div_ceil(tile), splits],
        )?;

        let Some(partial) = partial else {
            return Ok(());
        };
        launch(
            "linear_sum",
            vec![
                Param::Read("partial_ptr", &partial),
                Param::Write("out_ptr", a.out),
                Param::Int("count", count),
                Param::Int("splits", splits),
            ],
            &[("BLOCK", Value::Integer(1024)), warps(4)],
            [count.div_ceil(1024), 1, 1],
        )
    }
}

operator! {
    /// Bounded SwiGLU fused with per-32 E4M3 quantization: `h = bf16(silu(min(gate, limit)) ·
    /// clamp(up, ±limit))` over `x` `[rows, 2 · width]` into `codes` `[rows, width]` E4M3 and
    /// `scales` `[rows, width / 32]` E8M0.
    SwigluQuant, SwigluQuantArgs = "swiglu_quant" {
        x: read,
        limit: float,
        codes: write,
        scales: write,
    }
}

struct SwigluQuantKernel;

impl Kernel<SwigluQuant> for SwigluQuantKernel {
    fn launch(&self, a: SwigluQuantArgs<'_>) -> Result<()> {
        let (rows, width) = (a.x.len(), a.codes.width());
        if rows == 0 {
            return Ok(());
        }
        let scales_shape = a.scales.shape();
        let swizzle_scales = scales_shape.len() == 1;
        if swizzle_scales {
            let expected = rows.next_multiple_of(128) * (width / 32).next_multiple_of(4);
            if !width.is_multiple_of(32)
                || scales_shape[0] != expected
                || a.scales.dtype() != DType::E8m0
            {
                return Err(Error::new(format!(
                    "swiglu_quant pre-swizzled 1D scales mismatch: got {:?} ({}), expected [{expected}] (u8)",
                    scales_shape,
                    a.scales.dtype().name()
                )));
            }
            if !is_sm10x()? || a.x.dtype() != DType::Bf16 || a.codes.dtype() != DType::Fp8 {
                return Err(Error::new(
                    "swiglu_quant pre-swizzled 1D scales require sm_100+ bf16 -> fp8",
                ));
            }
        }
        if is_sm10x()?
            && (swizzle_scales || rows >= 192)
            && width.is_multiple_of(32)
            && a.x.dtype() == DType::Bf16
            && a.codes.dtype() == DType::Fp8
            && a.scales.dtype() == DType::E8m0
        {
            let n_u4 = rows * (width / 8);
            let module = compute::module(
                HC_ROPE_QUANT_SM100,
                &[
                    ("kernel", Value::Text("swiglu_quant_sm100")),
                    ("swizzle_scales", Value::Bool(swizzle_scales)),
                ],
            )?;
            let mut args = vec![
                Arg::Read(a.x),
                Arg::Write(a.codes),
                Arg::Write(a.scales),
                Arg::from(rows),
                Arg::from(width),
                Arg::from(a.limit),
            ];
            return compute::launch(&module, Grid::linear(n_u4.div_ceil(256)), &mut args);
        }

        launch(
            "swiglu_quant",
            vec![
                Param::Read("x_ptr", a.x),
                Param::Write("codes_ptr", a.codes),
                Param::Write("scales_ptr", a.scales),
                Param::Int("width", width),
                Param::Float("limit", a.limit),
            ],
            &[("BLOCK", Value::Integer(1024)), warps(4)],
            [rows, width.div_ceil(1024), 1],
        )
    }
}

operator! {
    /// Small-batch (`rows <= 16`) `wo_b` (`width == 5120, depth == 2048`) MXFP8 WarpSplitK linear
    /// fused with NVSwitch Lamport `multimem.st` publish (`op = 6`), eliminating `dsv41_ll_publish`.
    BlockLinearPublish, BlockLinearPublishArgs = "block_linear_publish" {
        axis: integer,
        codes: read,
        a_scale: read,
        weight: read,
        scale: read,
        out: write,
    }
}

struct BlockLinearPublishKernel;

fn select_publish_schedule(
    rows: usize,
    columns: usize,
    depth: usize,
    sms: usize,
) -> (usize, usize, usize, usize) {
    let n_tiles = columns / 128;
    let mut bm = if rows <= 32 { 32usize } else { 64usize };
    if bm == 64 && n_tiles * rows.div_ceil(64) < 64 && n_tiles * rows.div_ceil(32) <= sms {
        bm = 32;
    }
    let base_tiles = n_tiles * rows.div_ceil(bm);
    let k_slabs = depth / 128;
    let splits_req = if base_tiles >= 64 || (base_tiles >= 40 && rows >= 32) {
        1usize
    } else {
        let max_sp = (sms / base_tiles.max(1)).min(k_slabs / 4).min(10);
        if max_sp <= 1 {
            1usize
        } else {
            (2..=max_sp)
                .rev()
                .find(|&s| k_slabs.is_multiple_of(s))
                .unwrap_or(max_sp)
        }
    };
    let chunk_k = match splits_req {
        1 => depth,
        _ => depth.div_ceil(splits_req).div_ceil(128) * 128,
    };
    let splits = depth.div_ceil(chunk_k);
    let grid_blocks = (base_tiles * splits).clamp(1, (if bm >= 64 { 2 } else { 3 }) * sms);
    (bm, splits, chunk_k, grid_blocks)
}

fn launch_publish_collective(
    axis: Axis,
    a: &mut BlockLinearPublishArgs<'_>,
    window: &mut collective::Symmetric,
    params: Sm100LinearParams,
) -> Result<()> {
    let module = compute::module(BLOCK_LINEAR_SM100, &[])?;
    let mut args = vec![
        Arg::Read(a.codes),
        Arg::Read(a.a_scale),
        Arg::Read(a.weight),
        Arg::Read(a.scale),
        Arg::Write(&mut *a.out),
        Arg::Write(&mut window.multicast),
        Arg::Write(&mut window.local),
    ];
    params.push_to(&mut args);
    collective::launch(axis, &module, Grid::linear(1), &mut args)
}

impl Kernel<BlockLinearPublish> for BlockLinearPublishKernel {
    fn launch(&self, mut a: BlockLinearPublishArgs<'_>) -> Result<()> {
        let rows = a.codes.len();
        if rows == 0 {
            return Ok(());
        }
        let axis = Axis::of(a.axis as u32)
            .ok_or_else(|| Error::new(format!("block_linear_publish: unknown axis {}", a.axis)))?;
        // The Lamport data ring the following fused HC all-reduce reads: the same named buffer
        // the Lamport module reserves ([`lamport_rings`]), shared on purpose.
        let mut window = lamport_rings(axis)?.ok_or_else(|| {
            Error::new("block_linear_publish: the axis has no Lamport ring buffer")
        })?;
        let (columns, depth) = (a.weight.len(), a.codes.width());
        let a_pitch = a.codes.width();
        let out_pitch = a.out.width();

        if rows <= 16 {
            let s_pitch = a.a_scale.width();
            let (rank, ranks) = (window.rank as usize, window.ranks as usize);
            return launch_publish_collective(
                axis,
                &mut a,
                &mut window,
                Sm100LinearParams {
                    rows,
                    columns,
                    depth,
                    a_pitch,
                    s_pitch,
                    out_pitch,
                    groups: 1,
                    splits: ranks,
                    chunk_k: depth,
                    bm: rank,
                    grid_blocks: 0,
                    op: 6,
                    release: 0,
                },
            );
        }

        // `17 <= rows <= 76` (BS=8/16): 1D 128x4 pre-swizzled `a_scale`. Match `BlockLinear`'s
        // exact `(bm, splits, chunk_k)` for 0-ULP bit identity, fusing NVSwitch `multimem.st`
        // publish directly into `op=8` (single-pass `tcgen05`) or `op=9+10` (split-K + publish).
        let k_sf = a_pitch / 32;
        let expected = rows.next_multiple_of(128) * k_sf.next_multiple_of(4);
        if a.a_scale.shape() != [expected] {
            return Err(Error::new(format!(
                "block_linear_publish pre-swizzled 1D a_scale mismatch: got {:?}, expected [{expected}]",
                a.a_scale.shape()
            )));
        }
        let s_pitch = k_sf / 4;
        let (bm, splits, chunk_k, grid_blocks) =
            select_publish_schedule(rows, columns, depth, device_sms()?);
        let (rank, ranks) = (window.rank as usize, window.ranks as usize);

        if splits == 1 {
            return launch_publish_collective(
                axis,
                &mut a,
                &mut window,
                Sm100LinearParams {
                    rows,
                    columns,
                    depth,
                    a_pitch,
                    s_pitch,
                    out_pitch,
                    groups: 1,
                    splits: ranks,
                    chunk_k: bm,
                    bm: rank,
                    grid_blocks,
                    op: 8,
                    release: 0,
                },
            );
        }

        let module = compute::module(BLOCK_LINEAR_SM100, &[])?;
        let mut partial = Tensor::temporary(&[splits, rows * out_pitch], DType::F32);
        let mut gemm_args = vec![
            Arg::Read(a.codes),
            Arg::Read(a.a_scale),
            Arg::Read(a.weight),
            Arg::Read(a.scale),
            Arg::Write(&mut *a.out),
            Arg::from(0i64),
            Arg::Write(&mut partial),
        ];
        Sm100LinearParams {
            rows,
            columns,
            depth,
            a_pitch,
            s_pitch,
            out_pitch,
            groups: 1,
            splits,
            chunk_k,
            bm,
            grid_blocks,
            op: 9,
            release: 0,
        }
        .push_to(&mut gemm_args);
        compute::launch(&module, Grid::linear(1), &mut gemm_args)?;

        let mut pub_args = vec![
            Arg::Read(&partial),
            Arg::from(0i64),
            Arg::from(0i64),
            Arg::from(0i64),
            Arg::Write(&mut *a.out),
            Arg::Write(&mut window.multicast),
            Arg::Write(&mut window.local),
        ];
        Sm100LinearParams {
            rows,
            columns,
            depth,
            a_pitch,
            s_pitch,
            out_pitch,
            groups: 1,
            splits: ranks,
            chunk_k: splits,
            bm: rank,
            grid_blocks: 0,
            op: 10,
            release: 0,
        }
        .push_to(&mut pub_args);
        collective::launch(axis, &module, Grid::linear(1), &mut pub_args)
    }
}

operator! {
    /// Low-latency `wq_b` (`rows <= 8`, `depth == 1280`) with bit-exact q-LoRA RMSNorm + per-32
    /// MXFP8 quantization fused directly into the WarpSplitK kernel (`op=14`).
    ///
    /// The kernel streams its weights before its dependency wait and reads `q_kv` after it, so
    /// the caller launches it directly after the projection that writes `q_kv`; its q-LoRA warps
    /// release its dependents right after that wait.
    BlockLinearQNorm, BlockLinearQNormArgs = "block_linear_qnorm" {
        q_kv: read,
        q_norm: read,
        weight: read,
        scale: read,
        out: write,
        eps: float,
    }
}

struct BlockLinearQNormKernel;

impl Kernel<BlockLinearQNorm> for BlockLinearQNormKernel {
    fn launch(&self, a: BlockLinearQNormArgs<'_>) -> Result<()> {
        let rows = a.q_kv.len();
        if rows == 0 {
            return Ok(());
        }
        let columns = a.out.width();
        let depth = a.q_norm.len();
        let a_pitch = a.q_kv.width();
        let out_pitch = a.out.width();
        let module = compute::module(BLOCK_LINEAR_SM100, &[])?;
        let mut args = vec![
            Arg::Read(a.q_kv),
            Arg::Read(a.q_norm),
            Arg::Read(a.weight),
            Arg::Read(a.scale),
            Arg::Write(&mut *a.out),
            Arg::from(0i64),
            Arg::from(0i64),
            Arg::from(rows),
            Arg::from(columns),
            Arg::from(depth),
            Arg::from(a_pitch),
            Arg::from(0i64),
            Arg::from(out_pitch),
            Arg::from(1i64),
            Arg::from(1i64),
            Arg::from(a.eps.to_bits() as i64),
            Arg::from(8i64),
            Arg::from(0i64),
            Arg::from(14i64),
            Arg::from(0i64),
        ];
        compute::launch(&module, Grid::linear(1), &mut args)
    }
}

pub(super) fn register() {
    register::kernel::<Quantize>("", QuantizeKernel);
    register::kernel::<BlockLinear>("", BlockLinearKernel);
    register::kernel::<BlockLinearQNorm>("", BlockLinearQNormKernel);
    register::kernel::<BlockLinearPublish>("", BlockLinearPublishKernel);
    register::kernel::<BlockLinearQuant>("", BlockLinearQuantKernel);
    register::kernel::<Bf16Linear>("", Bf16LinearKernel);
    register::kernel::<SwigluQuant>("", SwigluQuantKernel);
}
