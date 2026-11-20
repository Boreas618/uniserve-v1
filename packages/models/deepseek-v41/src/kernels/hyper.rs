//! Sinkhorn hyper-connection kernels: stream expansion, mix/Sinkhorn weights, reduce, post, and
//! fused post/reduce/RMSNorm/MXFP8 quantization.

use layers::nn::HyperStreams;
use layers::ops::TensorExt;
use uniserve::compute::{self, Arg, Grid, Value};
use uniserve::kernel::Kernel;
use uniserve::tensor::{DType, Tensor};
use uniserve::{Result, register};

use super::{DEVICE_SMS, HC_ROPE_QUANT_SM100, Param, launch, warps};

operator! {
    /// Fused hyper-connection mix and Sinkhorn weights: computes `mixes = (x · weightᵀ) ·
    /// rsqrt(mean(x²) + norm_eps)` and writes `pre`, `post` and `comb` into `out` `[tokens,
    /// (2 + hc) · hc]` FP32.
    HcSpread, HcSpreadArgs = "hc_spread" {
        x: read,
        weight: read,
        scale: read,
        base: read,
        iterations: integer,
        norm_eps: float,
        eps: float,
        out: write,
    }
}

struct HcSpreadKernel;

const MIX_DEPTH: usize = 32;
const MIX_PROGRAMS: usize = 2 * DEVICE_SMS;


impl Kernel<HcSpread> for HcSpreadKernel {
    fn launch(&self, a: HcSpreadArgs<'_>) -> Result<()> {
        let tokens = a.x.len();
        let width = a.x.shape().iter().skip(1).product::<usize>();
        let mixes = a.weight.len();
        let hc = HyperStreams::from_sinkhorn_mixes(mixes);
        if tokens == 0 {
            return Ok(());
        }

        let padded = mixes.next_power_of_two().max(16);
        let sm100_hc_shape = hc == 4
            && mixes == 24
            && padded == 32
            && width.is_multiple_of(128)
            && a.x.dtype() == DType::Bf16
            && a.weight.dtype() == DType::F32;

        let (runs, partial) = if sm100_hc_shape && tokens <= 16 {
            let (bt, target_runs) = (4usize, 80usize);
            let chunk = width.div_ceil(target_runs).div_ceil(128) * 128;
            let runs = width.div_ceil(chunk);
            let mut partial = Tensor::temporary(&[runs, tokens, padded + 1], DType::F32);
            let module = compute::module(
                HC_ROPE_QUANT_SM100,
                &[
                    ("kernel", Value::Text("hc_mix_sm100")),
                    ("bt", Value::from(bt)),
                ],
            )?;
            let mut args = vec![
                Arg::Read(a.x),
                Arg::Read(a.weight),
                Arg::Write(&mut partial),
                Arg::Integer(tokens),
                Arg::Integer(width),
                Arg::Integer(chunk),
            ];
            compute::launch(
                &module,
                Grid {
                    blocks: [tokens.div_ceil(bt), runs, 1],
                },
                &mut args,
            )?;
            (runs, partial)
        } else if sm100_hc_shape {
            // Blackwell `sm_100a` `tcgen05` BF16 2-split exact-FP32 `hc_mix` + fused `sq_sum`
            // (`BM = 64`, `K_SLAB = 128`, `STAGES = 2`, 3 CTAs/SM): 1.5x-3.4x faster across
            // BS=8..128 (`tokens >= 17`) with `dot_rel <= 1.5e-6`, `sq_rel <= 1e-7`.
            let target_runs = if tokens <= 128 { 80usize } else { 32usize };
            let chunk = width.div_ceil(target_runs).div_ceil(128) * 128;
            let runs = width.div_ceil(chunk);
            let mut partial = Tensor::temporary(&[runs, tokens, padded + 1], DType::F32);
            let module = compute::module(
                HC_ROPE_QUANT_SM100,
                &[("kernel", Value::Text("hc_mix_tcgen05_sm100"))],
            )?;
            let mut args = vec![
                Arg::Read(a.x),
                Arg::Read(a.weight),
                Arg::Write(&mut partial),
                Arg::Integer(tokens),
                Arg::Integer(width),
                Arg::Integer(chunk),
            ];
            compute::launch(
                &module,
                Grid {
                    blocks: [tokens.div_ceil(64), runs, 1],
                },
                &mut args,
            )?;
            (runs, partial)
        } else {
            let (block_t, warp_count) = match tokens {
                0..=256 => (16, 4),
                _ => (128, 8),
            };
            let tiles = tokens.div_ceil(block_t);
            let runs = MIX_PROGRAMS.div_ceil(tiles).clamp(1, (width / 256).max(1));
            let chunk = width.div_ceil(runs).div_ceil(MIX_DEPTH) * MIX_DEPTH;
            let runs = width.div_ceil(chunk);
            let mut partial = Tensor::temporary(&[runs, tokens, padded + 1], DType::F32);
            let shape = [
                ("MIXES", Value::from(mixes)),
                ("PADDED", Value::from(padded)),
            ];

            launch(
                "hc_mix",
                vec![
                    Param::Read("x_ptr", a.x),
                    Param::Read("fn_ptr", a.weight),
                    Param::Write("partial_ptr", &mut partial),
                    Param::Int("tokens", tokens),
                    Param::Int("width", width),
                    Param::Int("chunk", chunk),
                ],
                &[
                    shape[0].clone(),
                    shape[1].clone(),
                    ("BLOCK_T", Value::from(block_t)),
                    ("BLOCK_K", Value::from(MIX_DEPTH)),
                    warps(warp_count),
                ],
                [tiles, runs, 1],
            )?;
            (runs, partial)
        };
        let shape = [
            ("MIXES", Value::from(mixes)),
            ("PADDED", Value::from(padded)),
        ];
        if hc == 4
            && mixes == 24
            && padded == 32
            && a.iterations >= 1
            && a.scale.dtype() == DType::F32
            && a.base.dtype() == DType::F32
            && a.out.dtype() == DType::F32
        {
            let module = compute::module(
                HC_ROPE_QUANT_SM100,
                &[("kernel", Value::Text("hc_mix_weights_sm100"))],
            )?;
            let mut args = vec![
                Arg::Read(&partial),
                Arg::Read(a.scale),
                Arg::Read(a.base),
                Arg::Write(a.out),
                Arg::Integer(tokens),
                Arg::Integer(width),
                Arg::Integer(runs),
                Arg::Integer(a.iterations),
                Arg::Float(a.norm_eps),
                Arg::Float(a.eps),
            ];
            return compute::launch(&module, Grid::linear(tokens), &mut args);
        }

        launch(
            "hc_mix_weights",
            vec![
                Param::Read("partial_ptr", &partial),
                Param::Read("scale_ptr", a.scale),
                Param::Read("base_ptr", a.base),
                Param::Write("out_ptr", a.out),
                Param::Int("tokens", tokens),
                Param::Int("width", width),
                Param::Int("runs", runs),
                Param::Int("iterations", a.iterations),
                Param::Float("norm_eps", a.norm_eps),
                Param::Float("eps", a.eps),
            ],
            &[
                ("HC", Value::from(hc)),
                shape[0].clone(),
                shape[1].clone(),
                warps(1),
            ],
            [tokens, 1, 1],
        )
    }
}

operator! {
    /// BF16-weight variant of [`HcSpread`]: consumes pre-cast `[24, hc * hidden]` BF16 mixing
    /// weights through single-pass `N=32` `hc_mix_tcgen05_bf16w_sm100` (`4 CTAs/SM`, 2x less
    /// weight HBM bandwidth) followed by `hc_mix_weights_sm100`.
    HcSpreadBf16, HcSpreadBf16Args = "hc_spread_bf16" {
        x: read,
        weight: read,
        scale: read,
        base: read,
        iterations: integer,
        norm_eps: float,
        eps: float,
        out: write,
    }
}

struct HcSpreadBf16Kernel;

impl Kernel<HcSpreadBf16> for HcSpreadBf16Kernel {
    fn launch(&self, a: HcSpreadBf16Args<'_>) -> Result<()> {
        let tokens = a.x.len();
        let width = a.x.shape().iter().skip(1).product::<usize>();
        let mixes = a.weight.len();
        let hc = HyperStreams::from_sinkhorn_mixes(mixes);
        if tokens == 0 {
            return Ok(());
        }

        let padded = mixes.next_power_of_two().max(16);
        let sm100_bf16w = hc == 4
            && mixes == 24
            && padded == 32
            && width.is_multiple_of(128)
            && a.x.dtype() == DType::Bf16
            && a.weight.dtype() == DType::Bf16;

        let (runs, partial) = if sm100_bf16w {
            let target_runs = if tokens <= 64 {
                80usize
            } else if tokens <= 128 {
                40usize
            } else {
                32usize
            };
            let chunk = width.div_ceil(target_runs).div_ceil(128) * 128;
            let runs = width.div_ceil(chunk);
            let mut partial = Tensor::temporary(&[runs, tokens, padded + 1], DType::F32);
            let module = compute::module(
                HC_ROPE_QUANT_SM100,
                &[("kernel", Value::Text("hc_mix_tcgen05_bf16w_sm100"))],
            )?;
            let mut args = vec![
                Arg::Read(a.x),
                Arg::Read(a.weight),
                Arg::Write(&mut partial),
                Arg::Integer(tokens),
                Arg::Integer(width),
                Arg::Integer(chunk),
            ];
            compute::launch(
                &module,
                Grid {
                    blocks: [tokens.div_ceil(64), runs, 1],
                },
                &mut args,
            )?;
            (runs, partial)
        } else {
            let (block_t, warp_count) = match tokens {
                0..=256 => (16, 4),
                _ => (128, 8),
            };
            let tiles = tokens.div_ceil(block_t);
            let runs = MIX_PROGRAMS.div_ceil(tiles).clamp(1, (width / 256).max(1));
            let chunk = width.div_ceil(runs).div_ceil(MIX_DEPTH) * MIX_DEPTH;
            let runs = width.div_ceil(chunk);
            let mut partial = Tensor::temporary(&[runs, tokens, padded + 1], DType::F32);
            launch(
                "hc_mix",
                vec![
                    Param::Read("x_ptr", a.x),
                    Param::Read("fn_ptr", a.weight),
                    Param::Write("partial_ptr", &mut partial),
                    Param::Int("tokens", tokens),
                    Param::Int("width", width),
                    Param::Int("chunk", chunk),
                ],
                &[
                    ("MIXES", Value::from(mixes)),
                    ("PADDED", Value::from(padded)),
                    ("BLOCK_T", Value::from(block_t)),
                    ("BLOCK_K", Value::from(MIX_DEPTH)),
                    warps(warp_count),
                ],
                [tiles, runs, 1],
            )?;
            (runs, partial)
        };

        if hc == 4
            && mixes == 24
            && padded == 32
            && a.iterations >= 1
            && a.scale.dtype() == DType::F32
            && a.base.dtype() == DType::F32
            && a.out.dtype() == DType::F32
        {
            let module = compute::module(
                HC_ROPE_QUANT_SM100,
                &[("kernel", Value::Text("hc_mix_weights_sm100"))],
            )?;
            let mut args = vec![
                Arg::Read(&partial),
                Arg::Read(a.scale),
                Arg::Read(a.base),
                Arg::Write(a.out),
                Arg::Integer(tokens),
                Arg::Integer(width),
                Arg::Integer(runs),
                Arg::Integer(a.iterations),
                Arg::Float(a.norm_eps),
                Arg::Float(a.eps),
            ];
            return compute::launch(&module, Grid::linear(tokens), &mut args);
        }

        launch(
            "hc_mix_weights",
            vec![
                Param::Read("partial_ptr", &partial),
                Param::Read("scale_ptr", a.scale),
                Param::Read("base_ptr", a.base),
                Param::Write("out_ptr", a.out),
                Param::Int("tokens", tokens),
                Param::Int("width", width),
                Param::Int("runs", runs),
                Param::Int("iterations", a.iterations),
                Param::Float("norm_eps", a.norm_eps),
                Param::Float("eps", a.eps),
            ],
            &[
                ("HC", Value::from(hc)),
                ("MIXES", Value::from(mixes)),
                ("PADDED", Value::from(padded)),
                warps(1),
            ],
            [tokens, 1, 1],
        )
    }
}

operator! {
    /// A sublayer's input from a token's streams `x` `[tokens, hc, dim]`, `out = Σ_i pre_i · x_i`.
    HcReduce, HcReduceArgs = "hc_reduce" { weights: read, x: read, first: integer, out: write }
}

struct HcReduceKernel;

impl Kernel<HcReduce> for HcReduceKernel {
    fn launch(&self, a: HcReduceArgs<'_>) -> Result<()> {
        let (tokens, dim) = (a.x.len(), a.out.width());
        let hc = a.x.shape().get(1).copied().unwrap_or(1);
        if tokens == 0 {
            return Ok(());
        }

        launch(
            "hc_reduce",
            vec![
                Param::Read("weights_ptr", a.weights),
                Param::Read("x_ptr", a.x),
                Param::Write("out_ptr", a.out),
                Param::Int("dim", dim),
            ],
            &[
                ("HC", Value::from(hc)),
                ("BLOCK", Value::Integer(1024)),
                ("FIRST", Value::Bool(a.first == 1)),
                warps(4),
            ],
            [tokens, dim.div_ceil(1024), 1],
        )
    }
}

operator! {
    /// Fused `hc_reduce + rms_norm + quantize` for `hc = 4`, `dim = 5120`: produces both the BF16
    /// normalized sublayer input `x_out` and its MXFP8 `(codes, scales)` in one `sm_100a` kernel.
    HcReduceNormQuant, HcReduceNormQuantArgs = "hc_reduce_norm_quant" {
        h: read,
        weights: read,
        gamma: read,
        first: integer,
        eps: float,
        x_out: write,
        codes: write,
        scales: write,
    }
}

struct HcReduceNormQuantKernel;

impl Kernel<HcReduceNormQuant> for HcReduceNormQuantKernel {
    fn launch(&self, a: HcReduceNormQuantArgs<'_>) -> Result<()> {
        let tokens = a.h.len();
        if tokens == 0 {
            return Ok(());
        }
        let module = compute::module(
            HC_ROPE_QUANT_SM100,
            &[("kernel", Value::Text("hc_reduce_rmsnorm_quant_sm100"))],
        )?;
        let mut args = vec![
            Arg::Read(a.h),
            Arg::Read(a.weights),
            Arg::Read(a.gamma),
            Arg::Write(a.x_out),
            Arg::Write(a.codes),
            Arg::Write(a.scales),
            Arg::Integer(a.first),
            Arg::Float(a.eps),
        ];
        compute::launch(&module, Grid::linear(tokens), &mut args)
    }
}

operator! {
    /// `out_j = post_j · f + Σ_i comb[i, j] · residual_i`.
    HcPost, HcPostArgs = "hc_post" { f: read, residual: read, weights: read, out: write }
}

struct HcPostKernel;

impl Kernel<HcPost> for HcPostKernel {
    fn launch(&self, a: HcPostArgs<'_>) -> Result<()> {
        let (tokens, dim, hc) = (a.f.len(), a.f.width(), HyperStreams::from_sinkhorn_mixes(a.weights.width()));
        if tokens == 0 {
            return Ok(());
        }

        if a.f.dtype() == DType::Bf16
            && hc == 4
            && dim.is_multiple_of(1024)
            && a.residual.dtype() == DType::Bf16
            && a.weights.dtype() == DType::F32
            && a.out.dtype() == DType::Bf16
        {
            let module = compute::module(
                HC_ROPE_QUANT_SM100,
                &[("kernel", Value::Text("hc_post_bf16_sm100"))],
            )?;
            let mut args = vec![
                Arg::Read(a.f),
                Arg::Read(a.residual),
                Arg::Read(a.weights),
                Arg::Write(a.out),
                Arg::Integer(dim),
            ];
            return compute::launch(
                &module,
                Grid {
                    blocks: [tokens, dim / 1024, 1],
                },
                &mut args,
            );
        }

        if a.f.dtype() == DType::F32
            && hc == 4
            && dim.is_multiple_of(1024)
            && a.residual.dtype() == DType::Bf16
            && a.weights.dtype() == DType::F32
            && a.out.dtype() == DType::Bf16
        {
            let module = compute::module(
                HC_ROPE_QUANT_SM100,
                &[("kernel", Value::Text("hc_post_from_f32_sm100"))],
            )?;
            let mut args = vec![
                Arg::Read(a.f),
                Arg::Read(a.residual),
                Arg::Read(a.weights),
                Arg::Write(a.out),
                Arg::Integer(dim),
            ];
            return compute::launch(
                &module,
                Grid {
                    blocks: [tokens, dim / 1024, 1],
                },
                &mut args,
            );
        }

        let cast_f = if a.f.dtype() != a.out.dtype() {
            Some(a.f.to_dtype(a.out.dtype())?)
        } else {
            None
        };
        let f_in = cast_f.as_ref().unwrap_or(a.f);

        launch(
            "hc_post",
            vec![
                Param::Read("f_ptr", f_in),
                Param::Read("residual_ptr", a.residual),
                Param::Read("weights_ptr", a.weights),
                Param::Write("out_ptr", a.out),
                Param::Int("dim", dim),
            ],
            &[
                ("HC", Value::from(hc)),
                ("BLOCK", Value::Integer(1024)),
                warps(4),
            ],
            [tokens, dim.div_ceil(1024), 1],
        )
    }
}

operator! {
    /// Fused `hc_post(BF16) + hc_reduce + rms_norm + quantize` for `hc = 4`, `dim = 5120`.
    HcPostReduceNormQuant, HcPostReduceNormQuantArgs = "hc_post_reduce_norm_quant" {
        f: read,
        residual: read,
        weights: read,
        gamma: read,
        eps: float,
        h_out: write,
        x_out: write,
        codes: write,
        scales: write,
    }
}

struct HcPostReduceNormQuantKernel;

impl Kernel<HcPostReduceNormQuant> for HcPostReduceNormQuantKernel {
    fn launch(&self, a: HcPostReduceNormQuantArgs<'_>) -> Result<()> {
        let tokens = a.f.len();
        if tokens == 0 {
            return Ok(());
        }
        // For large batches (`tokens >= 256`), the 160-thread streaming kernel fits 8 CTAs/SM
        // (1,216 resident CTAs -> 1 wave at M=512) with `ld/st.global.cs` (+0.40 ms across 82L);
        // below 256 tokens, keep the 320-thread 4-CTA/SM low-latency kernel.
        let kernel = if tokens >= 256 {
            "hc_post_reduce_norm_quant_stream_sm100"
        } else {
            "hc_post_reduce_norm_quant_sm100"
        };
        let module = compute::module(HC_ROPE_QUANT_SM100, &[("kernel", Value::Text(kernel))])?;
        let mut args = vec![
            Arg::Read(a.f),
            Arg::Read(a.residual),
            Arg::Read(a.weights),
            Arg::Read(a.gamma),
            Arg::Write(a.h_out),
            Arg::Write(a.x_out),
            Arg::Write(a.codes),
            Arg::Write(a.scales),
            Arg::Float(a.eps),
        ];
        compute::launch(&module, Grid::linear(tokens), &mut args)
    }
}

operator! {
    /// `out[t, i] = x[t]` for each of `out`'s streams.
    HcExpand, HcExpandArgs = "hc_expand" { x: read, out: write }
}

struct HcExpandKernel;

impl Kernel<HcExpand> for HcExpandKernel {
    fn launch(&self, a: HcExpandArgs<'_>) -> Result<()> {
        let (tokens, dim) = (a.x.len(), a.x.width());
        let hc = a.out.shape().get(1).copied().unwrap_or(1);
        if tokens == 0 {
            return Ok(());
        }

        launch(
            "hc_expand",
            vec![
                Param::Read("x_ptr", a.x),
                Param::Write("out_ptr", a.out),
                Param::Int("dim", dim),
            ],
            &[
                ("HC", Value::from(hc)),
                ("BLOCK", Value::Integer(1024)),
                warps(4),
            ],
            [tokens, dim.div_ceil(1024), 1],
        )
    }
}

pub(super) fn register() {
    register::kernel::<HcSpread>("", HcSpreadKernel);
    register::kernel::<HcSpreadBf16>("", HcSpreadBf16Kernel);
    register::kernel::<HcReduce>("", HcReduceKernel);
    register::kernel::<HcReduceNormQuant>("", HcReduceNormQuantKernel);
    register::kernel::<HcPostReduceNormQuant>("", HcPostReduceNormQuantKernel);
    register::kernel::<HcPost>("", HcPostKernel);
    register::kernel::<HcExpand>("", HcExpandKernel);
}
