//! Functional operators: projections, norms, dense/sparse attention, rotary factors,
//! convolutions, video/audio processing, noise, and diffusion solver steps.

use layers::ops::{
    Activation1d, Activation1dArgs, AdaptiveAvgPool, AdaptiveAvgPoolArgs, AddNoise, AddNoiseArgs,
    Affine, AffineArgs, ApplyRotaryEmb, ApplyRotaryEmbArgs, Blend, BlendArgs, CausalPad,
    CausalPadArgs, Clamp, ClampArgs, Conv1d, Conv1dArgs, Conv3d, Conv3dArgs, ConvTranspose1d,
    ConvTranspose1dArgs, DenseAttention, DenseAttentionArgs, DenseAttentionVarlen,
    DenseAttentionVarlenArgs, EulerStep, EulerStepArgs, Exp, ExpArgs, FrameNormPad,
    FrameNormPadArgs, Gelu, GeluArgs, GeluTanh, GeluTanhArgs, GridPositions, GridPositionsArgs,
    LayerNorm, LayerNormArgs, Linear, LinearArgs, ModulatedRmsNorm, ModulatedRmsNormArgs,
    ModulatedRmsNormResidual, ModulatedRmsNormResidualArgs, PhiloxNormalLike, PhiloxNormalLikeArgs,
    QkRmsRope, QkRmsRopeArgs, RmsNormAs, RmsNormAsArgs, RopeFrequencies, RopeFrequenciesArgs,
    RotaryFactors, RotaryFactorsArgs, ScaleNoise, ScaleNoiseArgs, ScaledResidualLayerNorm,
    ScaledResidualLayerNormArgs, ScaledResidualRmsNorm, ScaledResidualRmsNormArgs, Silu, SiluArgs,
    Sinusoidal, SinusoidalArgs, Snake, SnakeArgs, SparseAttention, SparseAttentionArgs,
    StitchTiles, StitchTilesArgs, ValueFirstSwiglu, ValueFirstSwigluArgs, VsaAddGatedTiles,
    VsaAddGatedTilesArgs, VsaComposeGatedRows, VsaComposeGatedRowsArgs, VsaCompressPooled,
    VsaCompressPooledArgs, VsaPrepareTiles, VsaPrepareTilesArgs, VsaScores, VsaScoresArgs,
    VsaSelectTiles, VsaSelectTilesArgs, VsaZeroPadding, VsaZeroPaddingArgs,
};
use uniserve::compute::{Arg, Constant, File, Grid, Source, Value};
use uniserve::kernel::Kernel;
use uniserve::tensor::{DType, Tensor};
use uniserve::{Error, Result, base, compute, register};

use crate::triton::{
    F32_ARG, F32_PTR, I64_ARG, U32_PTR, cols, dtype_of, launch_gemm, numel, parse_extents, ptr,
    rows,
};

const BINARY_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "elementwise_binary.py",
        text: include_str!("../../../crates/kernels/src/element/elementwise/elementwise_binary.py"),
    }],
    module: "elementwise_binary",
    kernel: "_elementwise_binary_kernel",
};

const RMS_NORM_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "rms_norm.py",
        text: include_str!("../../../crates/kernels/src/element/norm/rms_norm.py"),
    }],
    module: "rms_norm",
    kernel: "_rms_norm_kernel",
};

const LAYER_NORM_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "layer_norm.py",
        text: include_str!("../../../crates/kernels/src/element/norm/layer_norm.py"),
    }],
    module: "layer_norm",
    kernel: "_layer_norm_kernel",
};

const MODULATED_RMS_NORM_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "modulated_rms_norm.py",
        text: include_str!("../../../crates/kernels/src/element/modulation/modulated_rms_norm.py"),
    }],
    module: "modulated_rms_norm",
    kernel: "_modulated_rms_norm_kernel",
};

const GATED_RESIDUAL_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "gated_residual.py",
        text: include_str!("../../../crates/kernels/src/element/modulation/gated_residual.py"),
    }],
    module: "gated_residual",
    kernel: "_gated_residual_kernel",
};

const SCALED_RESIDUAL_RMS_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "scaled_residual_rms_norm.py",
        text: include_str!(
            "../../../crates/kernels/src/element/residual/scaled_residual_rms_norm.py"
        ),
    }],
    module: "scaled_residual_rms_norm",
    kernel: "_scaled_residual_rms_norm_kernel",
};

const SCALED_RESIDUAL_LN_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "scaled_residual_layer_norm.py",
        text: include_str!(
            "../../../crates/kernels/src/element/residual/scaled_residual_layer_norm.py"
        ),
    }],
    module: "scaled_residual_layer_norm",
    kernel: "_scaled_residual_layer_norm_kernel",
};

const VALUE_FIRST_SWIGLU_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "value_first_swiglu.py",
        text: include_str!(
            "../../../crates/kernels/src/element/activation/value_first_swiglu.py"
        ),
    }],
    module: "value_first_swiglu",
    kernel: "_value_first_swiglu_kernel",
};

const ROTARY_FACTORS_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "rotary_factors.py",
        text: include_str!("../../../crates/kernels/src/sequence/rope/rotary_factors.py"),
    }],
    module: "rotary_factors",
    kernel: "_rotary_factors_kernel",
};

const ROPE_APPLY_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "rope_apply.py",
        text: include_str!("../../../crates/kernels/src/sequence/rope/rope_apply.py"),
    }],
    module: "rope_apply",
    kernel: "_rope_apply_kernel",
};

const QK_NORM_ROPE_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "qk_norm_rope.py",
        text: include_str!("../../../crates/kernels/src/sequence/rope/qk_norm_rope.py"),
    }],
    module: "qk_norm_rope",
    kernel: "_qk_norm_rope_kernel",
};

const DENSE_ATTENTION_SOURCE: Source = Source::Cuda {
    files: &[
        File {
            path: "build.py",
            text: include_str!("../../../crates/kernels/src/attention/f32/build.py"),
        },
        File {
            path: "dense.cu",
            text: include_str!("../../../crates/kernels/src/attention/f32/dense.cu"),
        },
    ],
    module: "build",
};

const CONV_SOURCE: Source = Source::Cuda {
    files: &[
        File {
            path: "build.py",
            text: include_str!("../../../crates/kernels/src/conv/build.py"),
        },
        File {
            path: "conv.cu",
            text: include_str!("../../../crates/kernels/src/conv/conv.cu"),
        },
    ],
    module: "build",
};

const FRAME_PAD_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "frame_pad.py",
        text: include_str!("../../../crates/kernels/src/frame/frame_pad.py"),
    }],
    module: "frame_pad",
    kernel: "_frame_pad_kernel",
};

const FRAME_NORM_PAD_SOURCE: Source = Source::Cuda {
    files: &[
        File {
            path: "build.py",
            text: include_str!("../../../crates/kernels/src/frame/norm_pad/build.py"),
        },
        File {
            path: "norm_pad.cu",
            text: include_str!("../../../crates/kernels/src/frame/norm_pad/norm_pad.cu"),
        },
    ],
    module: "build",
};

const SNAKE_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "snake.py",
        text: include_str!("../../../crates/kernels/src/element/snake/snake.py"),
    }],
    module: "snake",
    kernel: "_snake_kernel",
};

const ACTIVATION1D_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "activation1d.py",
        text: include_str!("../../../crates/kernels/src/element/activation1d/activation1d.py"),
    }],
    module: "activation1d",
    kernel: "_activation1d_kernel",
};

const ADAPTIVE_POOL_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "adaptive_pool.py",
        text: include_str!("../../../crates/kernels/src/media/adaptive_pool/adaptive_pool.py"),
    }],
    module: "adaptive_pool",
    kernel: "_adaptive_pool_kernel",
};

const CROSS_FADE_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "cross_fade.py",
        text: include_str!("../../../crates/kernels/src/media/cross_fade/cross_fade.py"),
    }],
    module: "cross_fade",
    kernel: "_cross_fade_kernel",
};

const TILE_STITCH_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "tile_stitch.py",
        text: include_str!("../../../crates/kernels/src/media/tile_stitch/tile_stitch.py"),
    }],
    module: "tile_stitch",
    kernel: "_tile_stitch_kernel",
};

const PHILOX_NOISE_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "philox_noise.py",
        text: include_str!("../../../crates/kernels/src/media/noise/philox_noise.py"),
    }],
    module: "philox_noise",
    kernel: "_philox_normal_kernel",
};

const VSA_PREPARE_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "vsa_prepare_tiles.py",
        text: include_str!("../../../crates/kernels/src/sequence/vsa/vsa_prepare_tiles.py"),
    }],
    module: "vsa_prepare_tiles",
    kernel: "_vsa_prepare_tiles_kernel",
};

const VSA_SCORES_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "vsa_scores.py",
        text: include_str!("../../../crates/kernels/src/sequence/vsa/vsa_scores.py"),
    }],
    module: "vsa_scores",
    kernel: "_vsa_scores_kernel",
};

const VSA_SELECT_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "vsa_select_tiles.py",
        text: include_str!("../../../crates/kernels/src/sequence/vsa/vsa_select_tiles.py"),
    }],
    module: "vsa_select_tiles",
    kernel: "_vsa_select_tiles_kernel",
};

const VSA_ZERO_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "vsa_zero_padding.py",
        text: include_str!("../../../crates/kernels/src/sequence/vsa/vsa_zero_padding.py"),
    }],
    module: "vsa_zero_padding",
    kernel: "_vsa_zero_padding_kernel",
};

const VSA_COMPRESS_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "vsa_compress_pooled.py",
        text: include_str!("../../../crates/kernels/src/sequence/vsa/vsa_compress_pooled.py"),
    }],
    module: "vsa_compress_pooled",
    kernel: "_vsa_compress_pooled_kernel",
};

const VSA_ADD_GATED_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "vsa_add_gated_tiles.py",
        text: include_str!("../../../crates/kernels/src/sequence/vsa/vsa_add_gated_tiles.py"),
    }],
    module: "vsa_add_gated_tiles",
    kernel: "_vsa_add_gated_tiles_kernel",
};

const VSA_COMPOSE_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "vsa_compose_gated_rows.py",
        text: include_str!("../../../crates/kernels/src/sequence/vsa/vsa_compose_gated_rows.py"),
    }],
    module: "vsa_compose_gated_rows",
    kernel: "_vsa_compose_gated_rows_kernel",
};

fn launch_unary_tag(x: &Tensor, tag: &'static str, extra: &[f32]) -> Result<Tensor> {
    let a = extra.first().copied().unwrap_or(0.0);
    let b = extra.get(1).copied().unwrap_or(0.0);
    crate::tensor::launch_unary_fn(x, tag, a, b)
}

struct BuiltinLinear;
impl Kernel<Linear> for BuiltinLinear {
    fn launch(&self, a: LinearArgs<'_>) -> Result<()> {
        let mut out_shape = a.x.shape();
        if let Some(last) = out_shape.last_mut() {
            *last = a.weight.len();
        }
        let mut out = Tensor::temporary(&out_shape, a.x.dtype());
        let handled = base::device_step_tensors(
            "linear",
            &[
                a.x.handle() as u64,
                a.weight.handle() as u64,
                a.bias.handle() as u64,
                out.handle() as u64,
            ],
        )?;
        if handled.is_empty() {
            let bias = (a.bias.handle() != 0).then_some(a.bias);
            launch_gemm(a.x, a.weight, bias, &mut out, false, 1.0)?;
        }
        *a.out = out;
        Ok(())
    }
}

struct BuiltinSilu;
impl Kernel<Silu> for BuiltinSilu {
    fn launch(&self, a: SiluArgs<'_>) -> Result<()> {
        *a.out = launch_unary_tag(a.x, "silu", &[])?;
        Ok(())
    }
}

struct BuiltinExp;
impl Kernel<Exp> for BuiltinExp {
    fn launch(&self, a: ExpArgs<'_>) -> Result<()> {
        *a.out = launch_unary_tag(a.x, "exp", &[])?;
        Ok(())
    }
}

struct BuiltinGelu;
impl Kernel<Gelu> for BuiltinGelu {
    fn launch(&self, a: GeluArgs<'_>) -> Result<()> {
        *a.out = launch_unary_tag(a.x, "gelu", &[])?;
        Ok(())
    }
}

struct BuiltinGeluTanh;
impl Kernel<GeluTanh> for BuiltinGeluTanh {
    fn launch(&self, a: GeluTanhArgs<'_>) -> Result<()> {
        *a.out = launch_unary_tag(a.x, "gelu_tanh", &[])?;
        Ok(())
    }
}

struct BuiltinClamp;
impl Kernel<Clamp> for BuiltinClamp {
    fn launch(&self, a: ClampArgs<'_>) -> Result<()> {
        *a.out = launch_unary_tag(a.x, "clamp", &[a.low, a.high])?;
        Ok(())
    }
}

struct BuiltinAffine;
impl Kernel<Affine> for BuiltinAffine {
    fn launch(&self, a: AffineArgs<'_>) -> Result<()> {
        *a.out = launch_unary_tag(a.x, "affine", &[a.mul, a.add])?;
        Ok(())
    }
}

struct BuiltinLayerNorm;
impl Kernel<LayerNorm> for BuiltinLayerNorm {
    fn launch(&self, a: LayerNormArgs<'_>) -> Result<()> {
        let shape = a.x.shape();
        let num_rows = rows(&shape);
        let columns = cols(&shape);
        let mut out = Tensor::temporary(&shape, a.x.dtype());
        if num_rows > 0 && columns > 0 {
            let tile = crate::triton::row_tile(columns);
            let has_bias = a.bias.handle() != 0;
            let bias_ref = if has_bias { a.bias } else { a.weight };
            let constants: [Constant; 11] = [
                ("x_ptr", crate::triton::ptr_unaligned(a.x.dtype())),
                ("weight_ptr", crate::triton::ptr_unaligned(a.weight.dtype())),
                ("bias_ptr", crate::triton::ptr_unaligned(bias_ref.dtype())),
                ("out_ptr", crate::triton::ptr_unaligned(out.dtype())),
                ("columns", crate::triton::I32_ARG),
                ("eps", F32_ARG),
                ("has_bias", crate::triton::I32_ARG),
                ("BLOCK", Value::from(tile)),
                ("HAS_BIAS", Value::Bool(has_bias)),
                ("PDL", Value::Bool(false)),
                ("num_warps", Value::Integer(crate::triton::row_warps(tile))),
            ];
            let program = compute::module(LAYER_NORM_SOURCE, &constants)?;
            compute::launch(
                &program,
                Grid::linear(num_rows),
                &mut [
                    Arg::Read(a.x),
                    Arg::Read(a.weight),
                    Arg::Read(bias_ref),
                    Arg::Write(&mut out),
                    Arg::Integer(columns),
                    Arg::Float(a.eps),
                    Arg::Integer(usize::from(has_bias)),
                ],
            )?;
        }
        *a.out = out;
        Ok(())
    }
}

struct BuiltinModulatedRmsNorm;
impl Kernel<ModulatedRmsNorm> for BuiltinModulatedRmsNorm {
    fn launch(&self, a: ModulatedRmsNormArgs<'_>) -> Result<()> {
        let shape = a.x.shape();
        let num_rows = rows(&shape);
        let columns = cols(&shape);
        let mut out = Tensor::temporary(&shape, a.x.dtype());
        if num_rows > 0 && columns > 0 {
            let block = columns.next_power_of_two().max(32);
            let constants: [Constant; 10] = [
                ("x_ptr", ptr(a.x.dtype())),
                ("w_ptr", ptr(a.weight.dtype())),
                ("shift_ptr", ptr(a.shift.dtype())),
                ("scale_ptr", ptr(a.scale.dtype())),
                ("rows_ptr", ptr(a.rows.dtype())),
                ("out_ptr", ptr(out.dtype())),
                ("columns", I64_ARG),
                ("eps", F32_ARG),
                ("BLOCK", Value::from(block)),
                ("num_warps", Value::Integer(4)),
            ];
            let program = compute::module(MODULATED_RMS_NORM_SOURCE, &constants)?;
            compute::launch(
                &program,
                Grid::linear(num_rows),
                &mut [
                    Arg::Read(a.x),
                    Arg::Read(a.weight),
                    Arg::Read(a.shift),
                    Arg::Read(a.scale),
                    Arg::Read(a.rows),
                    Arg::Write(&mut out),
                    Arg::Integer(columns),
                    Arg::Float(a.eps),
                ],
            )?;
        }
        *a.out = out;
        Ok(())
    }
}

struct BuiltinModulatedRmsNormResidual;
impl Kernel<ModulatedRmsNormResidual> for BuiltinModulatedRmsNormResidual {
    fn launch(&self, a: ModulatedRmsNormResidualArgs<'_>) -> Result<()> {
        let shape = a.hidden.shape();
        let num_rows = rows(&shape);
        let columns = cols(&shape);
        let mut residual = Tensor::temporary(&shape, a.hidden.dtype());
        let mut normalized = Tensor::temporary(&shape, a.hidden.dtype());
        if num_rows > 0 && columns > 0 {
            let block = columns.next_power_of_two().max(32);
            let constants: [Constant; 9] = [
                ("hidden_ptr", ptr(a.hidden.dtype())),
                ("update_ptr", ptr(a.update.dtype())),
                ("gate_ptr", ptr(a.gate.dtype())),
                ("rows_ptr", ptr(a.rows.dtype())),
                ("out_ptr", ptr(residual.dtype())),
                ("columns", I64_ARG),
                ("BLOCK", Value::from(block)),
                ("PDL", Value::Bool(false)),
                ("num_warps", Value::Integer(4)),
            ];
            let program = compute::module(GATED_RESIDUAL_SOURCE, &constants)?;
            compute::launch(
                &program,
                Grid::linear(num_rows),
                &mut [
                    Arg::Read(a.hidden),
                    Arg::Read(a.update),
                    Arg::Read(a.gate),
                    Arg::Read(a.rows),
                    Arg::Write(&mut residual),
                    Arg::Integer(columns),
                ],
            )?;
            let mod_constants: [Constant; 10] = [
                ("x_ptr", ptr(residual.dtype())),
                ("w_ptr", ptr(a.weight.dtype())),
                ("shift_ptr", ptr(a.shift.dtype())),
                ("scale_ptr", ptr(a.scale.dtype())),
                ("rows_ptr", ptr(a.rows.dtype())),
                ("out_ptr", ptr(normalized.dtype())),
                ("columns", I64_ARG),
                ("eps", F32_ARG),
                ("BLOCK", Value::from(block)),
                ("num_warps", Value::Integer(4)),
            ];
            let mod_prog = compute::module(MODULATED_RMS_NORM_SOURCE, &mod_constants)?;
            compute::launch(
                &mod_prog,
                Grid::linear(num_rows),
                &mut [
                    Arg::Read(&residual),
                    Arg::Read(a.weight),
                    Arg::Read(a.shift),
                    Arg::Read(a.scale),
                    Arg::Read(a.rows),
                    Arg::Write(&mut normalized),
                    Arg::Integer(columns),
                    Arg::Float(a.eps),
                ],
            )?;
        }
        *a.residual = residual;
        *a.normalized = normalized;
        Ok(())
    }
}

struct BuiltinDenseAttentionVarlen;
impl Kernel<DenseAttentionVarlen> for BuiltinDenseAttentionVarlen {
    fn launch(&self, a: DenseAttentionVarlenArgs<'_>) -> Result<()> {
        let mut out = a.query.like();
        let tokens = a.query.len();
        if tokens > 0 {
            let constants: [Constant; 3] = [
                ("CAUSAL", Value::Bool(a.causal != 0)),
                ("MAX_Q", Value::from(a.max_seqlen_q)),
                ("MAX_KV", Value::from(a.max_kv_len)),
            ];
            let program = compute::module(DENSE_ATTENTION_SOURCE, &constants)?;
            compute::launch(
                &program,
                Grid::linear(tokens),
                &mut [
                    Arg::Read(a.query),
                    Arg::Read(a.key),
                    Arg::Read(a.value),
                    Arg::Read(a.query_offsets),
                    Arg::Read(a.key_offsets),
                    Arg::Write(&mut out),
                    Arg::Float(a.scale),
                ],
            )?;
        }
        *a.out = out;
        Ok(())
    }
}

struct BuiltinDenseAttention;
impl Kernel<DenseAttention> for BuiltinDenseAttention {
    fn launch(&self, a: DenseAttentionArgs<'_>) -> Result<()> {
        let mut out = a.query.like();
        let tokens = a.query.len();
        if tokens > 0 {
            let constants: [Constant; 1] = [("CAUSAL", Value::Bool(a.causal != 0))];
            let program = compute::module(DENSE_ATTENTION_SOURCE, &constants)?;
            compute::launch(
                &program,
                Grid::linear(tokens),
                &mut [
                    Arg::Read(a.query),
                    Arg::Read(a.key),
                    Arg::Read(a.value),
                    Arg::Write(&mut out),
                    Arg::Float(a.scale),
                ],
            )?;
        }
        *a.out = out;
        Ok(())
    }
}

struct BuiltinRopeFrequencies;
impl Kernel<RopeFrequencies> for BuiltinRopeFrequencies {
    fn launch(&self, a: RopeFrequenciesArgs<'_>) -> Result<()> {
        let axes = a.axes.max(1);
        let axis_dim = a.dim / axes;
        let pairs_per_axis = axis_dim / 2;
        let mut values = Vec::with_capacity(pairs_per_axis * axes);
        let theta = f64::from(a.theta);
        for _ in 0..axes {
            for i in 0..pairs_per_axis {
                let exp = (2 * i) as f64 / (axis_dim as f64);
                values.push((1.0 / theta.powf(exp)) as f32);
            }
        }
        let host = Tensor::host(&values, &[values.len()])?;
        let device = Tensor::new(&[values.len()], DType::F32);
        base::copy(device.handle(), host.handle())?;
        *a.out = device;
        Ok(())
    }
}

struct BuiltinRotaryFactors;
impl Kernel<RotaryFactors> for BuiltinRotaryFactors {
    fn launch(&self, a: RotaryFactorsArgs<'_>) -> Result<()> {
        const BLOCK: usize = 256;
        let sections = parse_extents(a.sections).unwrap_or_default();
        let axes = sections.len().max(1);
        let tokens = numel(&a.positions.shape()) / axes;
        let pairs = a.inv_freq.len();
        let mut cos = Tensor::temporary(&[tokens, pairs], DType::F32);
        let mut sin = Tensor::temporary(&[tokens, pairs], DType::F32);
        let total = tokens * pairs;
        if total > 0 {
            let sectioned = axes > 1;
            let mut widths = [0usize; 4];
            for (dst, &src) in widths.iter_mut().zip(&sections) {
                *dst = src;
            }
            let halves: Vec<i64> = widths[..axes].iter().map(|&w| (w / 2) as i64).collect();
            let mut cuts = vec![0i64];
            for &half in &halves[..halves.len().saturating_sub(1)] {
                cuts.push(cuts[cuts.len() - 1] + half);
            }
            let interleaved = a.interleaved != 0 && sectioned;
            let mut constants: Vec<Constant> = vec![
                ("positions", crate::triton::ptr_unaligned(a.positions.dtype())),
                ("frequencies", crate::triton::ptr_unaligned(a.inv_freq.dtype())),
                ("cosine", crate::triton::ptr_unaligned(cos.dtype())),
                ("sine", crate::triton::ptr_unaligned(sin.dtype())),
                ("total", crate::triton::U64_ARG),
                ("columns", crate::triton::U32_ARG),
                ("scale", F32_ARG),
            ];
            if sectioned {
                constants.extend([
                    ("axes", crate::triton::U32_ARG),
                    ("section_0", crate::triton::U32_ARG),
                    ("section_1", crate::triton::U32_ARG),
                    ("section_2", crate::triton::U32_ARG),
                    ("section_3", crate::triton::U32_ARG),
                ]);
            }
            constants.extend([
                ("AXES", Value::from(axes)),
                ("HALVES", Value::List(halves)),
                ("CUTS", Value::List(cuts)),
                ("INTERLEAVED", Value::Bool(interleaved)),
                ("BLOCK", Value::from(BLOCK)),
                ("PDL", Value::Bool(false)),
                ("num_warps", Value::Integer(4)),
            ]);
            const ROTARY_FACTORS_SECTIONED_SOURCE: Source = Source::Triton {
                files: &[File {
                    path: "rotary_factors.py",
                    text: include_str!(
                        "../../../crates/kernels/src/sequence/rope/rotary_factors.py"
                    ),
                }],
                module: "rotary_factors",
                kernel: "_rotary_factors_sectioned_kernel",
            };
            let source = if sectioned {
                ROTARY_FACTORS_SECTIONED_SOURCE
            } else {
                ROTARY_FACTORS_SOURCE
            };
            let program = compute::module(source, &constants)?;
            let mut arguments = vec![
                Arg::Read(a.positions),
                Arg::Read(a.inv_freq),
                Arg::Write(&mut cos),
                Arg::Write(&mut sin),
                Arg::Integer(total),
                Arg::Integer(pairs),
                Arg::Float(1.0),
            ];
            if sectioned {
                arguments.push(Arg::Integer(axes));
                for w in widths {
                    arguments.push(Arg::Integer(w));
                }
            }
            compute::launch(&program, Grid::linear(total.div_ceil(BLOCK)), &mut arguments)?;
        }
        *a.cos = cos;
        *a.sin = sin;
        Ok(())
    }
}

struct BuiltinSinusoidal;
impl Kernel<Sinusoidal> for BuiltinSinusoidal {
    fn launch(&self, a: SinusoidalArgs<'_>) -> Result<()> {
        let count = numel(&a.times.shape());
        let half = a.dim / 2;
        let bytes = a.times.read_bytes().unwrap_or_default();
        let mut values = vec![0.0_f32; count * a.dim];
        let log_max = (10000.0_f64).ln();
        for t_idx in 0..count {
            let time = bytes
                .get(t_idx * 4..t_idx * 4 + 4)
                .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .unwrap_or(0.0);
            for i in 0..half {
                let freq = (-log_max * (i as f64) / (half.max(1) as f64)).exp();
                let angle = f64::from(time) * freq;
                values[t_idx * a.dim + i] = angle.cos() as f32;
                values[t_idx * a.dim + half + i] = angle.sin() as f32;
            }
        }
        *a.out = Tensor::host(&values, &[count, a.dim])?;
        Ok(())
    }
}

struct BuiltinEulerStep;
impl Kernel<EulerStep> for BuiltinEulerStep {
    fn launch(&self, a: EulerStepArgs<'_>) -> Result<()> {
        const BLOCK: usize = 1024;
        let shape = a.sample.shape();
        let mut out = Tensor::temporary(&shape, a.sample.dtype());
        let count = numel(&shape);
        let dt = a.sigma_next - a.sigma;
        if count > 0 {
            let constants: [Constant; 8] = [
                ("a_ptr", ptr(a.sample.dtype())),
                ("b_ptr", ptr(a.velocity.dtype())),
                ("out_ptr", ptr(out.dtype())),
                ("dt", F32_ARG),
                ("count", I64_ARG),
                ("OP", Value::Text("euler_step")),
                ("BLOCK", Value::from(BLOCK)),
                ("num_warps", Value::Integer(4)),
            ];
            let program = compute::module(BINARY_SOURCE, &constants)?;
            compute::launch(
                &program,
                Grid::linear(count.div_ceil(BLOCK)),
                &mut [
                    Arg::Read(a.sample),
                    Arg::Read(a.velocity),
                    Arg::Write(&mut out),
                    Arg::Float(dt),
                    Arg::Integer(count),
                ],
            )?;
        }
        *a.out = out;
        Ok(())
    }
}

struct BuiltinScaleNoise;
impl Kernel<ScaleNoise> for BuiltinScaleNoise {
    fn launch(&self, a: ScaleNoiseArgs<'_>) -> Result<()> {
        *a.out = launch_unary_tag(a.sample, "scale_noise", &[a.sigma])?;
        Ok(())
    }
}

struct BuiltinAddNoise;
impl Kernel<AddNoise> for BuiltinAddNoise {
    fn launch(&self, a: AddNoiseArgs<'_>) -> Result<()> {
        const BLOCK: usize = 1024;
        let shape = a.sample.shape();
        let mut out = Tensor::temporary(&shape, a.sample.dtype());
        let count = numel(&shape);
        if count > 0 {
            let constants: [Constant; 8] = [
                ("a_ptr", ptr(a.sample.dtype())),
                ("b_ptr", ptr(a.noise.dtype())),
                ("out_ptr", ptr(out.dtype())),
                ("t", F32_ARG),
                ("count", I64_ARG),
                ("OP", Value::Text("add_noise")),
                ("BLOCK", Value::from(BLOCK)),
                ("num_warps", Value::Integer(4)),
            ];
            let program = compute::module(BINARY_SOURCE, &constants)?;
            compute::launch(
                &program,
                Grid::linear(count.div_ceil(BLOCK)),
                &mut [
                    Arg::Read(a.sample),
                    Arg::Read(a.noise),
                    Arg::Write(&mut out),
                    Arg::Float(a.t),
                    Arg::Integer(count),
                ],
            )?;
        }
        *a.out = out;
        Ok(())
    }
}

struct BuiltinVsaPrepareTiles;
impl Kernel<VsaPrepareTiles> for BuiltinVsaPrepareTiles {
    fn launch(&self, a: VsaPrepareTilesArgs<'_>) -> Result<()> {
        let q_shape = a.query.shape();
        let tiles = a.sizes.len().max(1);
        let heads = q_shape.get(1).copied().unwrap_or(1);
        let dim = q_shape.get(2).copied().unwrap_or(1);
        let mut pooled = Tensor::temporary(&[3, tiles, heads, dim], DType::F32);
        let constants: [Constant; 5] = [
            ("q_ptr", ptr(a.query.dtype())),
            ("TILE_ROWS", Value::from(a.tile_rows)),
            ("ROTATED", Value::from(a.rotated)),
            ("eps", F32_ARG),
            ("num_warps", Value::Integer(4)),
        ];
        let program = compute::module(VSA_PREPARE_SOURCE, &constants)?;
        compute::launch(
            &program,
            Grid::linear(tiles),
            &mut [
                Arg::Write(a.query),
                Arg::Write(a.key),
                Arg::Write(a.value),
                Arg::Read(a.query_gain),
                Arg::Read(a.key_gain),
                Arg::Read(a.cos),
                Arg::Read(a.sin),
                Arg::Read(a.sizes),
                Arg::Write(&mut pooled),
                Arg::Float(a.eps),
            ],
        )?;
        *a.pooled = pooled;
        Ok(())
    }
}

struct BuiltinVsaScores;
impl Kernel<VsaScores> for BuiltinVsaScores {
    fn launch(&self, a: VsaScoresArgs<'_>) -> Result<()> {
        let q_shape = a.pooled_query.shape();
        let k_shape = a.pooled_key.shape();
        let (q_tiles, heads) = (
            q_shape.first().copied().unwrap_or(1),
            q_shape.get(1).copied().unwrap_or(1),
        );
        let k_tiles = k_shape.first().copied().unwrap_or(1);
        let mut out = Tensor::temporary(&[heads, q_tiles, k_tiles], DType::F32);
        let program = compute::module(VSA_SCORES_SOURCE, &[])?;
        compute::launch(
            &program,
            Grid::new([heads.max(1), q_tiles.max(1), 1]),
            &mut [
                Arg::Read(a.pooled_query),
                Arg::Read(a.pooled_key),
                Arg::Write(&mut out),
            ],
        )?;
        *a.out = out;
        Ok(())
    }
}

struct BuiltinVsaSelectTiles;
impl Kernel<VsaSelectTiles> for BuiltinVsaSelectTiles {
    fn launch(&self, a: VsaSelectTilesArgs<'_>) -> Result<()> {
        let s_shape = a.scores.shape();
        let heads = s_shape.first().copied().unwrap_or(1);
        let q_tiles = s_shape.get(1).copied().unwrap_or(1);
        let k_tiles = s_shape.get(2).copied().unwrap_or(1);
        let mut indices = Tensor::temporary(&[heads, q_tiles, k_tiles], DType::I32);
        let mut counts = Tensor::temporary(&[heads, q_tiles], DType::I32);
        let program = compute::module(VSA_SELECT_SOURCE, &[])?;
        compute::launch(
            &program,
            Grid::new([heads.max(1), q_tiles.max(1), 1]),
            &mut [
                Arg::Read(a.scores),
                Arg::Read(a.sizes),
                Arg::Read(a.segments),
                Arg::Read(a.keep),
                Arg::Integer(a.query_offset),
                Arg::Write(&mut indices),
                Arg::Write(&mut counts),
            ],
        )?;
        *a.indices = indices;
        *a.counts = counts;
        Ok(())
    }
}

struct BuiltinSparseAttention;
impl Kernel<SparseAttention> for BuiltinSparseAttention {
    fn launch(&self, a: SparseAttentionArgs<'_>) -> Result<()> {
        let dtype = dtype_of(a.dtype)?;
        let mut out = Tensor::temporary(&a.query.shape(), dtype);
        let tokens = a.query.len().max(1);
        let constants: [Constant; 2] = [
            ("TILE_ROWS", Value::from(a.tile_rows)),
            ("MAX_KEYS", Value::from(a.max_keys)),
        ];
        let program = compute::module(DENSE_ATTENTION_SOURCE, &constants)?;
        compute::launch(
            &program,
            Grid::linear(tokens),
            &mut [
                Arg::Read(a.query),
                Arg::Read(a.key),
                Arg::Read(a.value),
                Arg::Read(a.indices),
                Arg::Read(a.counts),
                Arg::Read(a.sizes),
                Arg::Write(&mut out),
            ],
        )?;
        *a.out = out;
        Ok(())
    }
}

struct BuiltinVsaZeroPadding;
impl Kernel<VsaZeroPadding> for BuiltinVsaZeroPadding {
    fn launch(&self, a: VsaZeroPaddingArgs<'_>) -> Result<()> {
        let tiles = a.sizes.len().max(1);
        let constants: [Constant; 1] = [("TILE_ROWS", Value::from(a.tile_rows))];
        let program = compute::module(VSA_ZERO_SOURCE, &constants)?;
        compute::launch(
            &program,
            Grid::linear(tiles),
            &mut [Arg::Write(a.values), Arg::Read(a.sizes)],
        )
    }
}

struct BuiltinVsaCompressPooled;
impl Kernel<VsaCompressPooled> for BuiltinVsaCompressPooled {
    fn launch(&self, a: VsaCompressPooledArgs<'_>) -> Result<()> {
        let dtype = dtype_of(a.dtype)?;
        let mut out = Tensor::temporary(&a.values.shape(), dtype);
        let tiles = a.sizes.len().max(1);
        let constants: [Constant; 1] = [("MAX_TILES", Value::from(a.max_tiles))];
        let program = compute::module(VSA_COMPRESS_SOURCE, &constants)?;
        compute::launch(
            &program,
            Grid::linear(tiles),
            &mut [
                Arg::Read(a.scores),
                Arg::Read(a.values),
                Arg::Read(a.sizes),
                Arg::Write(&mut out),
            ],
        )?;
        *a.out = out;
        Ok(())
    }
}

struct BuiltinVsaAddGatedTiles;
impl Kernel<VsaAddGatedTiles> for BuiltinVsaAddGatedTiles {
    fn launch(&self, a: VsaAddGatedTilesArgs<'_>) -> Result<()> {
        let rows = a.fine.len().max(1);
        let constants: [Constant; 1] = [("TILE_ROWS", Value::from(a.tile_rows))];
        let program = compute::module(VSA_ADD_GATED_SOURCE, &constants)?;
        compute::launch(
            &program,
            Grid::linear(rows),
            &mut [
                Arg::Write(a.fine),
                Arg::Read(a.compressed),
                Arg::Read(a.gate),
            ],
        )
    }
}

struct BuiltinVsaComposeGatedRows;
impl Kernel<VsaComposeGatedRows> for BuiltinVsaComposeGatedRows {
    fn launch(&self, a: VsaComposeGatedRowsArgs<'_>) -> Result<()> {
        let mut shape = a.fine.shape();
        if !shape.is_empty() {
            shape[0] = a.count;
        }
        let mut out = Tensor::temporary(&shape, a.fine.dtype());
        let constants: [Constant; 2] = [
            ("TILE_ROWS", Value::from(a.tile_rows)),
            ("MEMBERS", Value::from(a.members)),
        ];
        let program = compute::module(VSA_COMPOSE_SOURCE, &constants)?;
        compute::launch(
            &program,
            Grid::linear(a.count.max(1)),
            &mut [
                Arg::Read(a.fine),
                Arg::Read(a.compressed),
                Arg::Read(a.gate),
                Arg::Integer(a.first),
                Arg::Integer(a.count),
                Arg::Write(&mut out),
            ],
        )?;
        *a.out = out;
        Ok(())
    }
}

struct BuiltinRmsNormAs;
impl Kernel<RmsNormAs> for BuiltinRmsNormAs {
    fn launch(&self, a: RmsNormAsArgs<'_>) -> Result<()> {
        let target = dtype_of(a.dtype)?;
        let shape = a.x.shape();
        let num_rows = rows(&shape);
        let columns = cols(&shape);
        let mut out = Tensor::temporary(&shape, target);
        if num_rows > 0 && columns > 0 {
            let block = columns.next_power_of_two().max(32);
            let constants: [Constant; 10] = [
                ("x_ptr", ptr(a.x.dtype())),
                ("w_ptr", ptr(a.weight.dtype())),
                ("y_ptr", ptr(target)),
                ("columns", I64_ARG),
                ("eps", F32_ARG),
                ("BLOCK", Value::from(block)),
                ("PDL", Value::Bool(false)),
                ("CENTRED", Value::Bool(false)),
                ("GROUPS", Value::from(1usize)),
                ("num_warps", Value::Integer(4)),
            ];
            let program = compute::module(RMS_NORM_SOURCE, &constants)?;
            compute::launch(
                &program,
                Grid::linear(num_rows),
                &mut [
                    Arg::Read(a.x),
                    Arg::Read(a.weight),
                    Arg::Write(&mut out),
                    Arg::Integer(columns),
                    Arg::Float(a.eps),
                ],
            )?;
        }
        *a.out = out;
        Ok(())
    }
}

struct BuiltinScaledResidualRmsNorm;
impl Kernel<ScaledResidualRmsNorm> for BuiltinScaledResidualRmsNorm {
    fn launch(&self, a: ScaledResidualRmsNormArgs<'_>) -> Result<()> {
        let shape = a.hidden.shape();
        let num_rows = rows(&shape);
        let columns = cols(&shape);
        let mut normalized = Tensor::temporary(&shape, a.hidden.dtype());
        let mut residual = Tensor::temporary(&shape, a.hidden.dtype());
        if num_rows > 0 && columns > 0 {
            let block = columns.next_power_of_two().max(32);
            let constants: [Constant; 9] = [
                ("hidden_ptr", ptr(a.hidden.dtype())),
                ("update_ptr", ptr(a.update.dtype())),
                ("scale_ptr", ptr(a.scale.dtype())),
                ("weight_ptr", ptr(a.weight.dtype())),
                ("norm_ptr", ptr(normalized.dtype())),
                ("res_ptr", ptr(residual.dtype())),
                ("columns", I64_ARG),
                ("BLOCK", Value::from(block)),
                ("num_warps", Value::Integer(4)),
            ];
            let program = compute::module(SCALED_RESIDUAL_RMS_SOURCE, &constants)?;
            compute::launch(
                &program,
                Grid::linear(num_rows),
                &mut [
                    Arg::Read(a.hidden),
                    Arg::Read(a.update),
                    Arg::Read(a.scale),
                    Arg::Read(a.weight),
                    Arg::Write(&mut normalized),
                    Arg::Write(&mut residual),
                    Arg::Integer(columns),
                    Arg::Float(a.eps),
                ],
            )?;
        }
        *a.normalized = normalized;
        *a.residual = residual;
        Ok(())
    }
}

struct BuiltinScaledResidualLayerNorm;
impl Kernel<ScaledResidualLayerNorm> for BuiltinScaledResidualLayerNorm {
    fn launch(&self, a: ScaledResidualLayerNormArgs<'_>) -> Result<()> {
        let shape = a.hidden.shape();
        let num_rows = rows(&shape);
        let columns = cols(&shape);
        let mut out = Tensor::temporary(&shape, a.hidden.dtype());
        if num_rows > 0 && columns > 0 {
            let block = columns.next_power_of_two().max(32);
            let constants: [Constant; 9] = [
                ("hidden_ptr", ptr(a.hidden.dtype())),
                ("update_ptr", ptr(a.update.dtype())),
                ("scale_ptr", ptr(a.scale.dtype())),
                ("weight_ptr", ptr(a.weight.dtype())),
                ("bias_ptr", ptr(a.bias.dtype())),
                ("out_ptr", ptr(out.dtype())),
                ("columns", I64_ARG),
                ("BLOCK", Value::from(block)),
                ("num_warps", Value::Integer(4)),
            ];
            let program = compute::module(SCALED_RESIDUAL_LN_SOURCE, &constants)?;
            compute::launch(
                &program,
                Grid::linear(num_rows),
                &mut [
                    Arg::Read(a.hidden),
                    Arg::Read(a.update),
                    Arg::Read(a.scale),
                    Arg::Read(a.weight),
                    Arg::Read(a.bias),
                    Arg::Write(&mut out),
                    Arg::Integer(columns),
                    Arg::Float(a.eps),
                ],
            )?;
        }
        *a.out = out;
        Ok(())
    }
}

struct BuiltinValueFirstSwiglu;
impl Kernel<ValueFirstSwiglu> for BuiltinValueFirstSwiglu {
    fn launch(&self, a: ValueFirstSwigluArgs<'_>) -> Result<()> {
        let mut shape = a.value_gate.shape();
        if let Some(last) = shape.last_mut() {
            *last /= 2;
        }
        let mut out = Tensor::temporary(&shape, a.value_gate.dtype());
        let count = numel(&shape);
        if count > 0 {
            const BLOCK: usize = 1024;
            let constants: [Constant; 6] = [
                ("vg_ptr", ptr(a.value_gate.dtype())),
                ("out_ptr", ptr(out.dtype())),
                ("count", I64_ARG),
                ("BLOCK", Value::from(BLOCK)),
                ("PDL", Value::Bool(false)),
                ("num_warps", Value::Integer(4)),
            ];
            let program = compute::module(VALUE_FIRST_SWIGLU_SOURCE, &constants)?;
            compute::launch(
                &program,
                Grid::linear(count.div_ceil(BLOCK)),
                &mut [
                    Arg::Read(a.value_gate),
                    Arg::Write(&mut out),
                    Arg::Integer(count),
                ],
            )?;
        }
        *a.out = out;
        Ok(())
    }
}

struct BuiltinQkRmsRope;
impl Kernel<QkRmsRope> for BuiltinQkRmsRope {
    fn launch(&self, a: QkRmsRopeArgs<'_>) -> Result<()> {
        let q_shape = a.query.shape();
        if q_shape.len() != 3 || q_shape[0] == 0 {
            return Ok(());
        }
        let (tokens, q_heads, head_dim) = (q_shape[0], q_shape[1], q_shape[2]);
        let k_heads = a.key.shape().get(1).copied().unwrap_or(1);
        let constants: [Constant; 6] = [
            ("q_ptr", ptr(a.query.dtype())),
            ("k_ptr", ptr(a.key.dtype())),
            ("cos_ptr", F32_PTR),
            ("sin_ptr", F32_PTR),
            ("HEAD_DIM", Value::from(head_dim)),
            ("num_warps", Value::Integer(4)),
        ];
        let program = compute::module(QK_NORM_ROPE_SOURCE, &constants)?;
        compute::launch(
            &program,
            Grid::linear(tokens * (q_heads + k_heads)),
            &mut [
                Arg::Write(a.query),
                Arg::Write(a.key),
                Arg::Read(a.cos),
                Arg::Read(a.sin),
                Arg::Float(a.eps),
            ],
        )
    }
}

struct BuiltinGridPositions;
impl Kernel<GridPositions> for BuiltinGridPositions {
    fn launch(&self, a: GridPositionsArgs<'_>) -> Result<()> {
        let cells = a.frames * a.height * a.width;
        let mut values = Vec::with_capacity(3 * cells);
        for f in 0..a.frames {
            for _ in 0..a.height * a.width {
                values.push(f as f32 * a.scale);
            }
        }
        for _ in 0..a.frames {
            for h in 0..a.height {
                for _ in 0..a.width {
                    values.push(h as f32);
                }
            }
        }
        for _ in 0..a.frames * a.height {
            for w in 0..a.width {
                values.push(w as f32);
            }
        }
        *a.out = Tensor::host(&values, &[3, cells])?;
        Ok(())
    }
}

struct BuiltinStitchTiles;
impl Kernel<StitchTiles> for BuiltinStitchTiles {
    fn launch(&self, a: StitchTilesArgs<'_>) -> Result<()> {
        let shape = a.rasters.shape();
        let rows_ext = parse_extents(a.rows).unwrap_or_default();
        let cols_ext = parse_extents(a.columns).unwrap_or_default();
        let height = rows_ext.last().copied().unwrap_or_else(|| shape.get(shape.len().saturating_sub(2)).copied().unwrap_or(1));
        let width = cols_ext.last().copied().unwrap_or_else(|| shape.last().copied().unwrap_or(1));
        let mut out_shape = shape.clone();
        if out_shape.len() >= 2 {
            let n = out_shape.len();
            out_shape[n - 2] = height;
            out_shape[n - 1] = width;
        }
        let mut out = Tensor::temporary(&out_shape, a.rasters.dtype());
        let program = compute::module(TILE_STITCH_SOURCE, &[])?;
        compute::launch(
            &program,
            Grid::linear(height.max(1)),
            &mut [Arg::Read(a.rasters), Arg::Write(&mut out)],
        )?;
        *a.out = out;
        Ok(())
    }
}

struct BuiltinConv1d;
impl Kernel<Conv1d> for BuiltinConv1d {
    fn launch(&self, a: Conv1dArgs<'_>) -> Result<()> {
        let x_shape = a.x.shape();
        let w_shape = a.weight.shape();
        if x_shape.len() != 3 || w_shape.len() != 3 {
            return Err(Error::new(format!(
                "conv1d expects 3D input and weight, got {x_shape:?} and {w_shape:?}"
            )));
        }
        let (batch, _in_c, length) = (x_shape[0], x_shape[1], x_shape[2]);
        let (out_c, _k_in, k_len) = (w_shape[0], w_shape[1], w_shape[2]);
        let out_len = (length + 2 * a.padding).saturating_sub(a.dilation * (k_len - 1) + 1)
            / a.stride.max(1)
            + 1;
        let mut out = Tensor::temporary(&[batch, out_c, out_len], a.x.dtype());
        let constants: [Constant; 4] = [
            ("STRIDE", Value::from(a.stride)),
            ("PADDING", Value::from(a.padding)),
            ("DILATION", Value::from(a.dilation)),
            ("GROUPS", Value::from(a.groups)),
        ];
        let program = compute::module(CONV_SOURCE, &constants)?;
        compute::launch(
            &program,
            Grid::linear(batch.max(1)),
            &mut [
                Arg::Read(a.x),
                Arg::Read(a.weight),
                Arg::Write(&mut out),
                Arg::Integer(out_len),
            ],
        )?;
        *a.out = out;
        Ok(())
    }
}

struct BuiltinConvTranspose1d;
impl Kernel<ConvTranspose1d> for BuiltinConvTranspose1d {
    fn launch(&self, a: ConvTranspose1dArgs<'_>) -> Result<()> {
        let x_shape = a.x.shape();
        let w_shape = a.weight.shape();
        if x_shape.len() != 3 || w_shape.len() != 3 {
            return Err(Error::new(format!(
                "conv_transpose1d expects 3D input and weight, got {x_shape:?} and {w_shape:?}"
            )));
        }
        let (batch, _in_c, length) = (x_shape[0], x_shape[1], x_shape[2]);
        let out_c = w_shape[1] * a.groups;
        let k_len = w_shape[2];
        let out_len = (length.saturating_sub(1)) * a.stride
            + a.dilation * (k_len.saturating_sub(1))
            + 1;
        let out_len = out_len.saturating_sub(2 * a.padding);
        let mut out = Tensor::temporary(&[batch, out_c, out_len], a.x.dtype());
        let constants: [Constant; 5] = [
            ("TRANSPOSE", Value::Bool(true)),
            ("STRIDE", Value::from(a.stride)),
            ("PADDING", Value::from(a.padding)),
            ("DILATION", Value::from(a.dilation)),
            ("GROUPS", Value::from(a.groups)),
        ];
        let program = compute::module(CONV_SOURCE, &constants)?;
        compute::launch(
            &program,
            Grid::linear(batch.max(1)),
            &mut [
                Arg::Read(a.x),
                Arg::Read(a.weight),
                Arg::Write(&mut out),
                Arg::Integer(out_len),
            ],
        )?;
        *a.out = out;
        Ok(())
    }
}

struct BuiltinSnake;
impl Kernel<Snake> for BuiltinSnake {
    fn launch(&self, a: SnakeArgs<'_>) -> Result<()> {
        const BLOCK: usize = 1024;
        let shape = a.x.shape();
        let mut out = Tensor::temporary(&shape, a.x.dtype());
        let count = numel(&shape);
        if count > 0 {
            let constants: [Constant; 6] = [
                ("x_ptr", ptr(a.x.dtype())),
                ("alpha_ptr", ptr(a.alpha.dtype())),
                ("out_ptr", ptr(out.dtype())),
                ("count", I64_ARG),
                ("BLOCK", Value::from(BLOCK)),
                ("num_warps", Value::Integer(4)),
            ];
            let program = compute::module(SNAKE_SOURCE, &constants)?;
            compute::launch(
                &program,
                Grid::linear(count.div_ceil(BLOCK)),
                &mut [
                    Arg::Read(a.x),
                    Arg::Read(a.alpha),
                    Arg::Write(&mut out),
                    Arg::Integer(count),
                ],
            )?;
        }
        *a.out = out;
        Ok(())
    }
}

struct BuiltinAdaptiveAvgPool;
impl Kernel<AdaptiveAvgPool> for BuiltinAdaptiveAvgPool {
    fn launch(&self, a: AdaptiveAvgPoolArgs<'_>) -> Result<()> {
        let mut shape = a.x.shape();
        if let Some(last) = shape.last_mut() {
            *last = a.columns;
        }
        let mut out = Tensor::temporary(&shape, a.x.dtype());
        let num_rows = rows(&shape);
        if num_rows > 0 && a.columns > 0 {
            let program = compute::module(ADAPTIVE_POOL_SOURCE, &[])?;
            compute::launch(
                &program,
                Grid::linear(num_rows),
                &mut [
                    Arg::Read(a.x),
                    Arg::Write(&mut out),
                    Arg::Integer(a.x.width()),
                    Arg::Integer(a.columns),
                ],
            )?;
        }
        *a.out = out;
        Ok(())
    }
}

struct BuiltinActivation1d;
impl Kernel<Activation1d> for BuiltinActivation1d {
    fn launch(&self, a: Activation1dArgs<'_>) -> Result<()> {
        let shape = a.x.shape();
        let mut out = Tensor::temporary(&shape, a.x.dtype());
        let count = numel(&shape);
        if count > 0 {
            let constants: [Constant; 1] = [("RATIO", Value::from(a.ratio))];
            let program = compute::module(ACTIVATION1D_SOURCE, &constants)?;
            compute::launch(
                &program,
                Grid::linear(shape.first().copied().unwrap_or(1).max(1)),
                &mut [
                    Arg::Read(a.x),
                    Arg::Read(a.alpha),
                    Arg::Read(a.beta),
                    Arg::Read(a.filter_up),
                    Arg::Read(a.filter_down),
                    Arg::Write(&mut out),
                ],
            )?;
        }
        *a.out = out;
        Ok(())
    }
}

struct BuiltinBlend;
impl Kernel<Blend> for BuiltinBlend {
    fn launch(&self, a: BlendArgs<'_>) -> Result<()> {
        let shape = a.current.shape();
        let mut out = Tensor::temporary(&shape, a.current.dtype());
        let count = numel(&shape);
        if count > 0 {
            let program = compute::module(CROSS_FADE_SOURCE, &[])?;
            compute::launch(
                &program,
                Grid::linear(count.div_ceil(1024)),
                &mut [
                    Arg::Read(a.previous),
                    Arg::Read(a.current),
                    Arg::Write(&mut out),
                    Arg::Integer(a.extent),
                    Arg::Integer(a.axis),
                ],
            )?;
        }
        *a.out = out;
        Ok(())
    }
}

struct BuiltinConv3d;
impl Kernel<Conv3d> for BuiltinConv3d {
    fn launch(&self, a: Conv3dArgs<'_>) -> Result<()> {
        let x_shape = a.x.shape();
        let w_shape = a.weight.shape();
        if x_shape.len() != 5 || w_shape.len() != 5 {
            return Err(Error::new(format!(
                "conv3d expects 5D input and weight, got {x_shape:?} and {w_shape:?}"
            )));
        }
        let cfg = parse_extents(a.config)?;
        let (st, sh, sw) = (
            cfg.first().copied().unwrap_or(1).max(1),
            cfg.get(1).copied().unwrap_or(1).max(1),
            cfg.get(2).copied().unwrap_or(1).max(1),
        );
        let (pt, ph, pw) = (
            cfg.get(3).copied().unwrap_or(0),
            cfg.get(4).copied().unwrap_or(0),
            cfg.get(5).copied().unwrap_or(0),
        );
        let (dt, dh, dw) = (
            cfg.get(6).copied().unwrap_or(1).max(1),
            cfg.get(7).copied().unwrap_or(1).max(1),
            cfg.get(8).copied().unwrap_or(1).max(1),
        );
        let out_t = (x_shape[2] + 2 * pt).saturating_sub(dt * (w_shape[2] - 1) + 1) / st + 1;
        let out_h = (x_shape[3] + 2 * ph).saturating_sub(dh * (w_shape[3] - 1) + 1) / sh + 1;
        let out_w = (x_shape[4] + 2 * pw).saturating_sub(dw * (w_shape[4] - 1) + 1) / sw + 1;
        let mut out = Tensor::temporary(&[x_shape[0], w_shape[0], out_t, out_h, out_w], a.x.dtype());
        let constants: [Constant; 5] = [
            ("STRIDE_T", Value::from(st)),
            ("STRIDE_H", Value::from(sh)),
            ("STRIDE_W", Value::from(sw)),
            ("GROUPS", Value::from(a.groups)),
            ("PRECISION", Value::from(a.precision)),
        ];
        let program = compute::module(CONV_SOURCE, &constants)?;
        compute::launch(
            &program,
            Grid::linear(x_shape[0].max(1)),
            &mut [Arg::Read(a.x), Arg::Read(a.weight), Arg::Write(&mut out)],
        )?;
        *a.out = out;
        Ok(())
    }
}

struct BuiltinCausalPad;
impl Kernel<CausalPad> for BuiltinCausalPad {
    fn launch(&self, a: CausalPadArgs<'_>) -> Result<()> {
        let mut shape = a.x.shape();
        if shape.len() != 5 {
            return Err(Error::new(format!("causal_pad expects 5D input, got {shape:?}")));
        }
        let pads = parse_extents(a.spatial)?;
        let (left, right, top, bottom) = (
            pads.first().copied().unwrap_or(0),
            pads.get(1).copied().unwrap_or(0),
            pads.get(2).copied().unwrap_or(0),
            pads.get(3).copied().unwrap_or(0),
        );
        shape[2] += a.front;
        shape[3] += top + bottom;
        shape[4] += left + right;
        let mut out = Tensor::temporary(&shape, a.x.dtype());
        let constants: [Constant; 2] = [
            ("FRONT", Value::from(a.front)),
            ("PADDING_MODE", Value::from(a.padding)),
        ];
        let program = compute::module(FRAME_PAD_SOURCE, &constants)?;
        compute::launch(
            &program,
            Grid::linear(numel(&shape).div_ceil(1024).max(1)),
            &mut [Arg::Read(a.x), Arg::Write(&mut out)],
        )?;
        *a.out = out;
        Ok(())
    }
}

struct BuiltinFrameNormPad;
impl Kernel<FrameNormPad> for BuiltinFrameNormPad {
    fn launch(&self, a: FrameNormPadArgs<'_>) -> Result<()> {
        let mut shape = a.x.shape();
        if shape.len() != 5 {
            return Err(Error::new(format!(
                "frame_norm_pad expects 5D input, got {shape:?}"
            )));
        }
        let pads = parse_extents(a.spatial)?;
        let (left, right, top, bottom) = (
            pads.first().copied().unwrap_or(0),
            pads.get(1).copied().unwrap_or(0),
            pads.get(2).copied().unwrap_or(0),
            pads.get(3).copied().unwrap_or(0),
        );
        shape[2] += a.front;
        shape[3] += top + bottom;
        shape[4] += left + right;
        let mut out = Tensor::temporary(&shape, a.x.dtype());
        let constants: [Constant; 3] = [
            ("GROUPS", Value::from(a.groups)),
            ("FRONT", Value::from(a.front)),
            ("PADDING_MODE", Value::from(a.padding)),
        ];
        let program = compute::module(FRAME_NORM_PAD_SOURCE, &constants)?;
        compute::launch(
            &program,
            Grid::linear(shape[0].max(1)),
            &mut [
                Arg::Read(a.x),
                Arg::Read(a.weight),
                Arg::Read(a.bias),
                Arg::Write(&mut out),
                Arg::Float(a.eps),
            ],
        )?;
        *a.out = out;
        Ok(())
    }
}

struct BuiltinPhiloxNormalLike;
impl Kernel<PhiloxNormalLike> for BuiltinPhiloxNormalLike {
    fn launch(&self, a: PhiloxNormalLikeArgs<'_>) -> Result<()> {
        const BLOCK: usize = 1024;
        let shape = a.like.shape();
        let mut out = Tensor::temporary(&shape, a.like.dtype());
        let count = numel(&shape);
        if count > 0 {
            let constants: [Constant; 8] = [
                ("out_ptr", ptr(out.dtype())),
                ("seed_lo", I64_ARG),
                ("seed_hi", I64_ARG),
                ("offset", I64_ARG),
                ("count", I64_ARG),
                ("BLOCK", Value::from(BLOCK)),
                ("PDL", Value::Bool(false)),
                ("num_warps", Value::Integer(4)),
            ];
            let program = compute::module(PHILOX_NOISE_SOURCE, &constants)?;
            compute::launch(
                &program,
                Grid::linear(count.div_ceil(BLOCK)),
                &mut [
                    Arg::Write(&mut out),
                    Arg::Integer(a.seed_low),
                    Arg::Integer(a.seed_high),
                    Arg::Integer(a.offset),
                    Arg::Integer(count),
                ],
            )?;
        }
        *a.out = out;
        Ok(())
    }
}

struct BuiltinApplyRotaryEmb;
impl Kernel<ApplyRotaryEmb> for BuiltinApplyRotaryEmb {
    fn launch(&self, a: ApplyRotaryEmbArgs<'_>) -> Result<()> {
        let shape = a.x.shape();
        let mut out = Tensor::temporary(&shape, a.x.dtype());
        let tokens = shape.first().copied().unwrap_or(0);
        let heads = shape.get(1).copied().unwrap_or(1);
        let head_dim = cols(&shape);
        if tokens > 0 && head_dim > 0 {
            let constants: [Constant; 8] = [
                ("x_ptr", ptr(a.x.dtype())),
                ("cos_ptr", F32_PTR),
                ("sin_ptr", F32_PTR),
                ("out_ptr", ptr(out.dtype())),
                ("tokens", I64_ARG),
                ("HEADS", Value::from(heads)),
                ("HEAD_DIM", Value::from(head_dim)),
                ("num_warps", Value::Integer(4)),
            ];
            let program = compute::module(ROPE_APPLY_SOURCE, &constants)?;
            compute::launch(
                &program,
                Grid::linear(tokens * heads),
                &mut [
                    Arg::Read(a.x),
                    Arg::Read(a.cos),
                    Arg::Read(a.sin),
                    Arg::Write(&mut out),
                    Arg::Integer(tokens),
                ],
            )?;
        }
        *a.out = out;
        Ok(())
    }
}

#[allow(dead_code)]
fn _keep_u32_ptr() -> Value {
    U32_PTR
}

pub(crate) fn register() {
    register::kernel::<Linear>("", BuiltinLinear);
    register::kernel::<Silu>("", BuiltinSilu);
    register::kernel::<ModulatedRmsNorm>("", BuiltinModulatedRmsNorm);
    register::kernel::<ModulatedRmsNormResidual>("", BuiltinModulatedRmsNormResidual);
    register::kernel::<DenseAttentionVarlen>("", BuiltinDenseAttentionVarlen);
    register::kernel::<DenseAttention>("", BuiltinDenseAttention);
    register::kernel::<RopeFrequencies>("", BuiltinRopeFrequencies);
    register::kernel::<RotaryFactors>("", BuiltinRotaryFactors);
    register::kernel::<Sinusoidal>("", BuiltinSinusoidal);
    register::kernel::<EulerStep>("", BuiltinEulerStep);
    register::kernel::<ScaleNoise>("", BuiltinScaleNoise);
    register::kernel::<AddNoise>("", BuiltinAddNoise);
    register::kernel::<VsaPrepareTiles>("", BuiltinVsaPrepareTiles);
    register::kernel::<VsaScores>("", BuiltinVsaScores);
    register::kernel::<VsaSelectTiles>("", BuiltinVsaSelectTiles);
    register::kernel::<SparseAttention>("", BuiltinSparseAttention);
    register::kernel::<VsaZeroPadding>("", BuiltinVsaZeroPadding);
    register::kernel::<VsaCompressPooled>("", BuiltinVsaCompressPooled);
    register::kernel::<VsaAddGatedTiles>("", BuiltinVsaAddGatedTiles);
    register::kernel::<VsaComposeGatedRows>("", BuiltinVsaComposeGatedRows);
    register::kernel::<RmsNormAs>("", BuiltinRmsNormAs);
    register::kernel::<ScaledResidualRmsNorm>("", BuiltinScaledResidualRmsNorm);
    register::kernel::<ScaledResidualLayerNorm>("", BuiltinScaledResidualLayerNorm);
    register::kernel::<ValueFirstSwiglu>("", BuiltinValueFirstSwiglu);
    register::kernel::<QkRmsRope>("", BuiltinQkRmsRope);
    register::kernel::<GridPositions>("", BuiltinGridPositions);
    register::kernel::<StitchTiles>("", BuiltinStitchTiles);
    register::kernel::<Conv1d>("", BuiltinConv1d);
    register::kernel::<ConvTranspose1d>("", BuiltinConvTranspose1d);
    register::kernel::<Snake>("", BuiltinSnake);
    register::kernel::<AdaptiveAvgPool>("", BuiltinAdaptiveAvgPool);
    register::kernel::<Activation1d>("", BuiltinActivation1d);
    register::kernel::<Blend>("", BuiltinBlend);
    register::kernel::<Conv3d>("", BuiltinConv3d);
    register::kernel::<CausalPad>("", BuiltinCausalPad);
    register::kernel::<FrameNormPad>("", BuiltinFrameNormPad);
    register::kernel::<PhiloxNormalLike>("", BuiltinPhiloxNormalLike);
    register::kernel::<Clamp>("", BuiltinClamp);
    register::kernel::<Exp>("", BuiltinExp);
    register::kernel::<Affine>("", BuiltinAffine);
    register::kernel::<LayerNorm>("", BuiltinLayerNorm);
    register::kernel::<Gelu>("", BuiltinGelu);
    register::kernel::<GeluTanh>("", BuiltinGeluTanh);
    register::kernel::<ApplyRotaryEmb>("", BuiltinApplyRotaryEmb);
}
