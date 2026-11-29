//! Quantization, block-scaled MXFP8 and BF16 linear projections, and bounded SwiGLU kernels.

use evoserve::compute::{self, Arg, Grid, Source, Value};
use evoserve::kernel::Kernel;
use evoserve::tensor::{DType, Tensor};
use evoserve::{Error, Result, register};

use super::{HC_ROPE_QUANT_SM100, Param, device_sms, is_sm100, launch, warps};

/// Self-authored Blackwell `sm_100a` native CUDA `tcgen05` MXFP8 dense/grouped linear library
/// (host-encoded TMA descriptors, double-buffered TMEM, vectorized PDL split-K reduction).
const BLOCK_LINEAR_SM100: Source = Source::Cuda {
    files: &[
        evoserve::kernel_file!("block_linear_sm100_build.py", "block_linear_sm100_build.py"),
        evoserve::kernel_file!("block_linear_sm100.cu", "block_linear_sm100.cu"),
    ],
    module: "block_linear_sm100_build",
};

operator! {
    /// Quantizes `x` `[rows, width]` BF16 per 32 channels to E4M3 `codes` `[rows, width]` and
    /// E8M0 exponent `scales` `[rows, width / 32]` U8.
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
                || a.scales.dtype() != DType::U8
            {
                return Err(Error::new(format!(
                    "quantize pre-swizzled 1D scales mismatch: got {:?} ({}), expected [{expected}] (u8)",
                    scales_shape,
                    a.scales.dtype().name()
                )));
            }
            if !is_sm100()? || a.x.dtype() != DType::Bf16 {
                return Err(Error::new(
                    "quantize pre-swizzled 1D scales require sm_100+ bf16 input",
                ));
            }
        }

        if is_sm100()? && width.is_multiple_of(32) && a.x.dtype() == DType::Bf16 {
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
        out: write,
    }
}

struct BlockLinearKernel;

/// The fewest channels of the depth one program of a split product sums.
const LINEAR_CHUNK: usize = 512;

/// The weight rows of one program of [`BlockLinear`] at a decode: the product's first operand.
const LINEAR_COLUMNS: usize = 128;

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
        let sm100 = is_sm100()?;

        // Self-authored Blackwell `sm_100a` `tcgen05` MXFP8 dense and fused grouped linear
        // (`block_linear_sm100.cu`): runs all groups in one persistent launch with zero weight
        // scale pre-packing and zero `swizzle_a_scale` overhead.
        let scale_rows = a.scale.len();
        let w_scale_block_n =
            if columns.is_multiple_of(32) && scale_rows == a.groups * (columns / 32) {
                32usize
            } else {
                0usize
            };
        if sm100
            && w_scale_block_n == 32
            && columns.is_multiple_of(128)
            && depth.is_multiple_of(128)
            && a.out.dtype() == DType::Bf16
            && a.codes.dtype() == DType::Fp8
            && a.a_scale.dtype() == DType::U8
            && a.scale.dtype() == DType::U8
        {
            let a_pitch = a.codes.width();
            let a_scale_swizzled = a.a_scale.shape().len() == 1;
            let s_pitch = if a_scale_swizzled {
                let k_sf = a_pitch / 32;
                let expected = rows.next_multiple_of(128) * k_sf.next_multiple_of(4);
                if a.a_scale.shape()[0] != expected {
                    return Err(Error::new(format!(
                        "block_linear pre-swizzled 1D a_scale mismatch: got {:?}, expected [{expected}]",
                        a.a_scale.shape()
                    )));
                }
                k_sf / 4
            } else {
                a.a_scale.width()
            };

            let (bm, splits_req) = if rows <= 16 && !a_scale_swizzled {
                // Keep small-batch (`rows <= 16`) 2D dispatch identical to protect BS=1..4 latency.
                let bm = if rows <= 8 { 8usize } else { 16usize };
                let base_tiles = a.groups * (columns / 128) * rows.div_ceil(bm);
                let max_sp = (depth / 512).max(1);
                let target_ctas = if a.groups > 1 { sms } else { 2 * sms };
                let raw_sp = target_ctas / base_tiles.max(1);
                let sp = if base_tiles >= sms {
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
                (bm, sp)
            } else {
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
                let n_tiles = a.groups * (columns / 128);
                if depth <= 2048 {
                    if bm == 128
                        && rows > 64
                        && n_tiles * rows.div_ceil(128) < 64
                        && n_tiles * rows.div_ceil(64) <= sms
                    {
                        bm = 64;
                    }
                    if bm == 64
                        && rows > 32
                        && n_tiles * rows.div_ceil(64) < 64
                        && n_tiles * rows.div_ceil(32) <= sms
                    {
                        bm = 32;
                    }
                }
                let base_tiles = n_tiles * rows.div_ceil(bm);
                let k_slabs = depth / 128;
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
            };
            let base_tiles = a.groups * (columns / 128) * rows.div_ceil(bm);
            let chunk_k = match splits_req {
                1 => depth,
                _ => depth.div_ceil(splits_req).div_ceil(128) * 128,
            };
            let splits = depth.div_ceil(chunk_k);
            let grid_blocks = (base_tiles * splits).clamp(1, (if bm >= 64 { 2 } else { 3 }) * sms);
            let out_pitch = a.out.width();
            let count = rows * out_pitch;
            let mut partial =
                (splits > 1).then(|| Tensor::temporary(&[splits, count], DType::F32));
            let op = if a_scale_swizzled { 4i64 } else { 0i64 };

            let module = compute::module(BLOCK_LINEAR_SM100, &[])?;
            let mut args = vec![
                Arg::Read(a.codes),
                Arg::Read(a.a_scale),
                Arg::Read(a.weight),
                Arg::Read(a.scale),
                Arg::Write(&mut *a.out),
                Arg::from(0i64),
                match partial.as_mut() {
                    Some(p) => Arg::Write(p),
                    None => Arg::from(0i64),
                },
                // No stream split-K (op 3): no tile counters.
                Arg::from(0i64),
                Arg::from(rows),
                Arg::from(columns),
                Arg::from(depth),
                Arg::from(a_pitch),
                Arg::from(s_pitch),
                Arg::from(out_pitch),
                Arg::from(a.groups),
                Arg::from(splits),
                Arg::from(chunk_k),
                Arg::from(bm),
                Arg::from(grid_blocks),
                Arg::from(op),
            ];
            return compute::launch(&module, Grid::linear(1), &mut args);
        }

        // Measured GB200 sm_100a MXFP8 tile, split-K, warp and pipeline configurations across
        // decode, DSpark verify (M=4..768) and prefill. Wide shallow projections (`wq_b`,
        // `indexer.wq_b`, `sh_dn`) run single-pass (`splits = 1`) to avoid extra `linear_sum`
        // launches and FP32 partial round-trips.
        let (tile, block_n, block_k, warp_count, stages, splits) = if a.groups > 1 {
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
        };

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
        let mut partial = match splits {
            1 => None,
            _ => Some(Tensor::temporary(&[splits, count], DType::F32)),
        };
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
            if out_scales_shape[0] != expected || a.out_scales.dtype() != DType::U8 {
                return Err(Error::new(format!(
                    "block_linear_quant_sm100 pre-swizzled 1D out_scales mismatch: got {:?} ({}), expected [{expected}] (u8)",
                    out_scales_shape,
                    a.out_scales.dtype().name()
                )));
            }
        }
        if !is_sm100()? {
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
                out: &mut tmp,
            })?;
            return QuantizeKernel.launch(QuantizeArgs {
                x: &tmp,
                codes: a.out_codes,
                scales: a.out_scales,
            });
        }

        let bm = if rows <= 8 {
            8usize
        } else if rows <= 16 {
            16usize
        } else if rows <= 32 {
            32usize
        } else {
            64usize
        };
        let sms = device_sms()?;
        let base_tiles = a.groups * (columns / 128) * rows.div_ceil(bm);
        // Target 2 CTAs/SM (`2 * sms`) so grouped `wo_a` saturates all 148 SMs in one wave across
        // BS=1..64 and 512-token prefill (`256` CTAs, `part <= 8 MiB` L2-resident, STAGES=4),
        // switching to single-pass (`splits = 1`, `0 B` partials) once `base_tiles >= sms`.
        let max_sp = (depth / 256).clamp(1, 16);
        let raw_sp = (2 * sms) / base_tiles.max(1);
        let splits_req = if base_tiles >= sms {
            1usize
        } else if raw_sp >= 16 && max_sp >= 16 {
            16usize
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
        let grid_blocks = (base_tiles * splits).clamp(1, (if bm >= 64 { 2 } else { 3 }) * sms);
        let a_pitch = a.codes.width();
        let s_pitch = a.a_scale.width();
        let count = rows * out_pitch;
        let mut partial = (splits > 1).then(|| Tensor::temporary(&[splits, count], DType::F32));

        let module = compute::module(BLOCK_LINEAR_SM100, &[])?;
        let op = if swizzle_scales { 2i64 } else { 1i64 };
        let mut args = vec![
            Arg::Read(a.codes),
            Arg::Read(a.a_scale),
            Arg::Read(a.weight),
            Arg::Read(a.scale),
            Arg::Write(a.out_codes),
            Arg::Write(a.out_scales),
            match partial.as_mut() {
                Some(p) => Arg::Write(p),
                None => Arg::from(0i64),
            },
            // No stream split-K (op 3): no tile counters.
            Arg::from(0i64),
            Arg::from(rows),
            Arg::from(columns),
            Arg::from(depth),
            Arg::from(a_pitch),
            Arg::from(s_pitch),
            Arg::from(out_pitch),
            Arg::from(a.groups),
            Arg::from(splits),
            Arg::from(chunk_k),
            Arg::from(bm),
            Arg::from(grid_blocks),
            Arg::from(op),
        ];
        compute::launch(&module, Grid::linear(1), &mut args)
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
    /// `scales` `[rows, width / 32]` U8.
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
                || a.scales.dtype() != DType::U8
            {
                return Err(Error::new(format!(
                    "swiglu_quant pre-swizzled 1D scales mismatch: got {:?} ({}), expected [{expected}] (u8)",
                    scales_shape,
                    a.scales.dtype().name()
                )));
            }
            if !is_sm100()?
                || a.x.dtype() != DType::Bf16
                || a.codes.dtype() != DType::Fp8
            {
                return Err(Error::new(
                    "swiglu_quant pre-swizzled 1D scales require sm_100+ bf16 -> fp8",
                ));
            }
        }
        if is_sm100()?
            && (swizzle_scales || rows >= 192)
            && width.is_multiple_of(32)
            && a.x.dtype() == DType::Bf16
            && a.codes.dtype() == DType::Fp8
            && a.scales.dtype() == DType::U8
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

pub(super) fn register() {
    register::kernel::<Quantize>("", QuantizeKernel);
    register::kernel::<BlockLinear>("", BlockLinearKernel);
    register::kernel::<BlockLinearQuant>("", BlockLinearQuantKernel);
    register::kernel::<Bf16Linear>("", Bf16LinearKernel);
    register::kernel::<SwigluQuant>("", SwigluQuantKernel);
}
