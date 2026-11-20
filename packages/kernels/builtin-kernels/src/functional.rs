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
    VsaSelectTiles, VsaSelectTilesArgs, VsaZeroPadding, VsaZeroPaddingArgs, binary, padding,
    precision,
};
use uniserve::compute::{Arg, Constant, File, Grid, Source, Value};
use uniserve::kernel::Kernel;
use uniserve::tensor::{DType, Tensor};
use uniserve::{Error, Result, base, compute, register};

use crate::tensor::{launch_binary, launch_unary_fn};
use crate::triton::{
    F32_ARG, F32_PTR, F32_PTR_UNALIGNED, I32_ARG, I32_PTR, I32_PTR_UNALIGNED, I64_ARG,
    I64_PTR_UNALIGNED, ROTARY_FACTORS_SECTIONED_SOURCE, ROTARY_FACTORS_SOURCE, U32_ARG, U64_ARG,
    abi_dtype_name, cols, dtype_of, extent, launch_copy_strided, launch_fill, launch_gemm,
    launch_scaled_add, native_dtype_code, numel, parse_extents, parse_ranges, ptr, ptr_unaligned,
    row_stride, row_tile, row_warps, rows,
};

const RMS_NORM_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "rms_norm.py",
        text: include_str!("../../../../backends/kernels/src/element/norm/rms_norm.py"),
    }],
    module: "rms_norm",
    kernel: "_rms_norm_kernel",
};

const LAYER_NORM_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "layer_norm.py",
        text: include_str!("../../../../backends/kernels/src/element/norm/layer_norm.py"),
    }],
    module: "layer_norm",
    kernel: "_layer_norm_kernel",
};

const MODULATED_RMS_NORM_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "modulated_rms_norm.py",
        text: include_str!("../../../../backends/kernels/src/element/modulation/modulated_rms_norm.py"),
    }],
    module: "modulated_rms_norm",
    kernel: "_modulated_rms_kernel",
};

const SCALED_RESIDUAL_RMS_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "scaled_residual_rms_norm.py",
        text: include_str!(
            "../../../../backends/kernels/src/element/residual/scaled_residual_rms_norm.py"
        ),
    }],
    module: "scaled_residual_rms_norm",
    kernel: "_scaled_residual_rms_norm_kernel",
};

const SCALED_RESIDUAL_LN_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "scaled_residual_layer_norm.py",
        text: include_str!(
            "../../../../backends/kernels/src/element/residual/scaled_residual_layer_norm.py"
        ),
    }],
    module: "scaled_residual_layer_norm",
    kernel: "_scaled_residual_layer_norm_kernel",
};

const VALUE_FIRST_SWIGLU_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "value_first_swiglu.py",
        text: include_str!(
            "../../../../backends/kernels/src/element/activation/value_first_swiglu.py"
        ),
    }],
    module: "value_first_swiglu",
    kernel: "_value_first_swiglu_kernel",
};

const ROPE_APPLY_FILES: &[File] = &[File {
    path: "rope_apply.py",
    text: include_str!("../../../../backends/kernels/src/sequence/rope/rope_apply.py"),
}];

const ROPE_APPLY_FULL_SOURCE: Source = Source::Triton {
    files: ROPE_APPLY_FILES,
    module: "rope_apply",
    kernel: "_rope_apply_full_kernel",
};

const ROPE_APPLY_NARROWED_SOURCE: Source = Source::Triton {
    files: ROPE_APPLY_FILES,
    module: "rope_apply",
    kernel: "_rope_apply_narrowed_kernel",
};

const QK_NORM_ROPE_UNWEIGHTED_FILES: &[File] = &[File {
    path: "qk_norm_rope.py",
    text: include_str!("../../../../backends/kernels/src/sequence/rope/qk_norm_rope.py"),
}];

const QK_NORM_ROPE_UNWEIGHTED_SOURCE: Source = Source::Triton {
    files: QK_NORM_ROPE_UNWEIGHTED_FILES,
    module: "qk_norm_rope",
    kernel: "_qk_norm_rope_unweighted_kernel",
};

const QK_NORM_ROPE_UNWEIGHTED_NARROWED_SOURCE: Source = Source::Triton {
    files: QK_NORM_ROPE_UNWEIGHTED_FILES,
    module: "qk_norm_rope",
    kernel: "_qk_norm_rope_unweighted_narrowed_kernel",
};

const DENSE_ATTENTION_F32_SOURCE: Source = Source::Cuda {
    files: &[
        File {
            path: "build.py",
            text: include_str!("../../../../backends/kernels/src/attention/f32/build.py"),
        },
        File {
            path: "dense.cu",
            text: include_str!("../../../../backends/kernels/src/attention/f32/dense.cu"),
        },
    ],
    module: "build",
};

const DENSE_ATTENTION_FA4_SOURCE: Source = Source::CuteDsl {
    files: &[
        File {
            path: "build.py",
            text: include_str!("../../../../backends/kernels/src/attention/fa4/build.py"),
        },
        File {
            path: "fa4.py",
            text: include_str!("../../../../backends/kernels/src/attention/fa4/fa4.py"),
        },
        File {
            path: "entry.cpp",
            text: include_str!("../../../../backends/kernels/src/attention/fa4/entry.cpp"),
        },
        File {
            path: "forward.toml",
            text: include_str!("../../../../backends/kernels/src/attention/fa4/forward.toml"),
        },
    ],
    module: "build",
};

const SPARSE_ATTENTION_SOURCE: Source = Source::Cuda {
    files: &[
        File {
            path: "build.py",
            text: include_str!("../../../../backends/kernels/src/attention/tcgen05/build.py"),
        },
        File {
            path: "attention.cu",
            text: include_str!("../../../../backends/kernels/src/attention/tcgen05/attention.cu"),
        },
        File {
            path: "unpaired-tile.patch",
            text: include_str!(
                "../../../../backends/kernels/src/attention/tcgen05/unpaired-tile.patch"
            ),
        },
    ],
    module: "build",
};

const CONV_SOURCE: Source = Source::Cuda {
    files: &[
        File {
            path: "build.py",
            text: include_str!("../../../../backends/kernels/src/conv/build.py"),
        },
        File {
            path: "conv.cu",
            text: include_str!("../../../../backends/kernels/src/conv/conv.cu"),
        },
    ],
    module: "build",
};

const FRAME_PAD_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "frame_pad.py",
        text: include_str!("../../../../backends/kernels/src/frame/frame_pad.py"),
    }],
    module: "frame_pad",
    kernel: "_frame_pad_kernel",
};

const FRAME_MOMENTS_SOURCE: Source = Source::Cuda {
    files: &[
        File {
            path: "build.py",
            text: include_str!("../../../../backends/kernels/src/frame/moments/build.py"),
        },
        File {
            path: "moments.cu",
            text: include_str!("../../../../backends/kernels/src/frame/moments/moments.cu"),
        },
    ],
    module: "build",
};

const FRAME_NORM_PAD_SOURCE: Source = Source::Cuda {
    files: &[
        File {
            path: "build.py",
            text: include_str!("../../../../backends/kernels/src/frame/norm_pad/build.py"),
        },
        File {
            path: "norm_pad.cu",
            text: include_str!("../../../../backends/kernels/src/frame/norm_pad/norm_pad.cu"),
        },
    ],
    module: "build",
};

const SNAKE_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "snake.py",
        text: include_str!("../../../../backends/kernels/src/element/snake/snake.py"),
    }],
    module: "snake",
    kernel: "_snake_kernel",
};

const ACTIVATION1D_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "activation1d.py",
        text: include_str!("../../../../backends/kernels/src/element/activation1d/activation1d.py"),
    }],
    module: "activation1d",
    kernel: "_activation1d_kernel",
};

const ADAPTIVE_POOL_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "adaptive_pool.py",
        text: include_str!("../../../../backends/kernels/src/media/adaptive_pool/adaptive_pool.py"),
    }],
    module: "adaptive_pool",
    kernel: "_adaptive_pool_kernel",
};

const CROSS_FADE_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "cross_fade.py",
        text: include_str!("../../../../backends/kernels/src/media/cross_fade/cross_fade.py"),
    }],
    module: "cross_fade",
    kernel: "_cross_fade_kernel",
};

const TILE_STITCH_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "tile_stitch.py",
        text: include_str!("../../../../backends/kernels/src/media/tile_stitch/tile_stitch.py"),
    }],
    module: "tile_stitch",
    kernel: "_tile_stitch_kernel",
};

const PHILOX_NOISE_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "philox_noise.py",
        text: include_str!("../../../../backends/kernels/src/media/noise/philox_noise.py"),
    }],
    module: "philox_noise",
    kernel: "_philox_noise_kernel",
};

const VSA_PREPARE_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "vsa_prepare_tiles.py",
        text: include_str!("../../../../backends/kernels/src/sequence/vsa/vsa_prepare_tiles.py"),
    }],
    module: "vsa_prepare_tiles",
    kernel: "_prepare_tiles_kernel",
};

const VSA_SCORES_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "vsa_scores.py",
        text: include_str!("../../../../backends/kernels/src/sequence/vsa/vsa_scores.py"),
    }],
    module: "vsa_scores",
    kernel: "_vsa_scores_kernel",
};

const VSA_SELECT_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "vsa_select_tiles.py",
        text: include_str!("../../../../backends/kernels/src/sequence/vsa/vsa_select_tiles.py"),
    }],
    module: "vsa_select_tiles",
    kernel: "_select_tiles_kernel",
};

const VSA_ZERO_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "vsa_zero_padding.py",
        text: include_str!("../../../../backends/kernels/src/sequence/vsa/vsa_zero_padding.py"),
    }],
    module: "vsa_zero_padding",
    kernel: "_zero_tile_padding_kernel",
};

const VSA_COMPRESS_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "vsa_compress_pooled.py",
        text: include_str!("../../../../backends/kernels/src/sequence/vsa/vsa_compress_pooled.py"),
    }],
    module: "vsa_compress_pooled",
    kernel: "_vsa_compress_pooled_kernel",
};

const VSA_ADD_GATED_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "vsa_add_gated_tiles.py",
        text: include_str!("../../../../backends/kernels/src/sequence/vsa/vsa_add_gated_tiles.py"),
    }],
    module: "vsa_add_gated_tiles",
    kernel: "_add_gated_tiles_kernel",
};

const VSA_COMPOSE_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "vsa_compose_gated_rows.py",
        text: include_str!("../../../../backends/kernels/src/sequence/vsa/vsa_compose_gated_rows.py"),
    }],
    module: "vsa_compose_gated_rows",
    kernel: "_compose_gated_rows_kernel",
};

/// Row block size shared by all VSA Triton kernels (`ops::vsa::BLOCK_ROWS`).
const VSA_BLOCK_ROWS: usize = 16;

fn launch_unary_tag(x: &Tensor, tag: &'static str, extra: &[f32]) -> Result<Tensor> {
    let a = extra.first().copied().unwrap_or(0.0);
    let b = extra.get(1).copied().unwrap_or(0.0);
    launch_unary_fn(x, tag, a, b)
}

fn cudnn_data_type(dtype: DType) -> Result<&'static str> {
    match dtype {
        DType::Bf16 => Ok("CUDNN_DATA_BFLOAT16"),
        DType::F32 => Ok("CUDNN_DATA_FLOAT"),
        other => Err(Error::new(format!(
            "conv supports bf16 or f32 operands, not {}",
            other.name()
        ))),
    }
}

fn is_channels_last(shape: &[usize], strides: &[usize]) -> bool {
    if shape.len() < 3 || shape.len() != strides.len() {
        return false;
    }
    let channels = shape[1];
    let mut expected = vec![0usize; shape.len()];
    expected[1] = 1;
    let mut inner = channels;
    for axis in (2..shape.len()).rev() {
        expected[axis] = inner;
        inner = inner.saturating_mul(shape[axis]);
    }
    expected[0] = inner;
    strides == expected && strides != crate::triton::contiguous_strides(shape)
}

/// Builds the `[extent, 3]` i32 axis lookup table (`tile, pos_in_tile, seam`) for `_tile_stitch_kernel`.
pub(crate) fn axis_stitch_table(ranges: &[(usize, usize)], total: usize) -> Vec<i32> {
    let mut table = vec![0i32; total * 3];
    for (tile_idx, &(start, end)) in ranges.iter().enumerate() {
        let prev_end = if tile_idx > 0 {
            ranges[tile_idx - 1].1
        } else {
            start
        };
        let seam = prev_end.saturating_sub(start);
        for pos in start..end.min(total) {
            let local = pos - start;
            let row_seam = if local < seam { seam } else { 0 };
            table[pos * 3] = tile_idx as i32;
            table[pos * 3 + 1] = local as i32;
            table[pos * 3 + 2] = row_seam as i32;
        }
    }
    table
}

/// Parses `"top,bottom,left,right"` spatial padding as documented by `minimax-h3`'s encoder.
fn parse_spatial_padding(spatial: &str) -> Result<(usize, usize, usize, usize)> {
    let pads = parse_extents(spatial)?;
    Ok((
        pads.first().copied().unwrap_or(0),
        pads.get(1).copied().unwrap_or(0),
        pads.get(2).copied().unwrap_or(0),
        pads.get(3).copied().unwrap_or(0),
    ))
}

/// Computes the `(row_stride, head_stride)` pair of a 3D `[tokens, heads, head_dim]` tensor.
fn attention_strides(tensor: &Tensor) -> Result<(usize, usize)> {
    let strides = tensor.strides();
    if strides.len() != 3 {
        return Err(Error::new(format!(
            "attention expects 3D [tokens, heads, head_dim], got strides {strides:?}"
        )));
    }
    Ok((strides[0], strides[1]))
}

/// Launches dense attention over FP32 (`attention/f32`) or BF16/F16 (`attention/fa4`).
#[allow(clippy::too_many_arguments)]
fn launch_dense_attention(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    offsets: Option<(&Tensor, &Tensor)>,
    max_seqlen_q: usize,
    scale: f32,
    causal: bool,
    out: &mut Tensor,
) -> Result<()> {
    let q_shape = query.shape();
    let k_shape = key.shape();
    if q_shape.len() != 3 || k_shape.len() != 3 {
        return Err(Error::new(format!(
            "dense_attention expects 3D [tokens, heads, head_dim], got {q_shape:?} and {k_shape:?}"
        )));
    }
    let (q_tokens, q_heads, head_dim) = (q_shape[0], q_shape[1], q_shape[2]);
    let (kv_tokens, kv_heads) = (k_shape[0], k_shape[1]);
    if q_tokens == 0 || kv_tokens == 0 {
        return Ok(());
    }

    let (q_st, q_sh) = attention_strides(query)?;
    let (kv_st, kv_sh) = attention_strides(key)?;
    let (o_st, o_sh) = attention_strides(out)?;
    let max_q_len = if max_seqlen_q > 0 {
        max_seqlen_q
    } else {
        q_tokens
    };
    let mask_name = if causal { "causal" } else { "dense" };
    let dtype_q = native_dtype_code(query.dtype());
    let dtype_kv = native_dtype_code(key.dtype());
    let dtype_o = native_dtype_code(out.dtype());

    if query.dtype() == DType::F32 {
        let varlen = offsets.is_some();
        let batch = offsets.map_or(1, |(q_off, _)| q_off.len().saturating_sub(1).max(1));
        let constants: [Constant; 2] = [
            ("mask", Value::Text(mask_name)),
            ("sequences", Value::Bool(varlen)),
        ];
        let program = compute::module(DENSE_ATTENTION_F32_SOURCE, &constants)?;
        // `window_left` is fixed to `-1` in `attention/f32/build.py`'s `metadata.json`.
        let mut args = vec![
            Arg::Write(out),
            Arg::Read(query),
            Arg::Read(key),
            Arg::Read(value),
        ];
        match offsets {
            Some((q_off, k_off)) => {
                args.push(Arg::Read(q_off));
                args.push(Arg::Read(k_off));
            }
            None => {
                args.push(Arg::Integer(0));
                args.push(Arg::Integer(0));
            }
        }
        args.extend([
            Arg::Integer(batch),
            Arg::Integer(q_tokens),
            Arg::Integer(kv_tokens),
            Arg::Integer(max_q_len),
            Arg::Integer(q_heads),
            Arg::Integer(kv_heads),
            Arg::Integer(head_dim),
            Arg::Integer(q_st),
            Arg::Integer(q_sh),
            Arg::Integer(kv_st),
            Arg::Integer(kv_sh),
            Arg::Integer(o_st),
            Arg::Integer(o_sh),
            Arg::Float(scale),
            Arg::Integer(usize::from(causal)),
            Arg::Integer(dtype_q),
            Arg::Integer(dtype_kv),
            Arg::Integer(dtype_o),
        ]);
        return compute::launch(&program, Grid::linear(1), &mut args);
    }

    if !matches!(query.dtype(), DType::Bf16 | DType::F16) {
        return Err(Error::new(format!(
            "dense_attention supports f32, bf16, and f16, not {}",
            query.dtype().name()
        )));
    }

    // FlashAttention-4 requires explicit sequence offsets; synthesize single-sequence offsets
    // when invoked through the unbatched `DenseAttention` op.
    let single_offsets = if offsets.is_none() {
        let q_host = Tensor::host(&[0u32, q_tokens as u32], &[2])?;
        let q_dev = Tensor::temporary(&[2], DType::U32);
        base::copy(q_dev.handle(), q_host.handle())?;
        let k_host = Tensor::host(&[0u32, kv_tokens as u32], &[2])?;
        let k_dev = Tensor::temporary(&[2], DType::U32);
        base::copy(k_dev.handle(), k_host.handle())?;
        Some((q_dev, k_dev))
    } else {
        None
    };
    let (q_off, k_off) = match (&offsets, &single_offsets) {
        (Some((q_off, k_off)), _) => (*q_off, *k_off),
        (None, Some((q_dev, k_dev))) => (q_dev, k_dev),
        (None, None) => unreachable!(),
    };
    let batch = q_off.len().saturating_sub(1).max(1);
    let constants: [Constant; 5] = [
        ("dtype", Value::Text(abi_dtype_name(query.dtype()))),
        ("head_dim", Value::from(head_dim)),
        ("q_heads", Value::from(q_heads)),
        ("kv_heads", Value::from(kv_heads)),
        ("mask", Value::Text(mask_name)),
    ];
    let program = compute::module(DENSE_ATTENTION_FA4_SOURCE, &constants)?;
    compute::launch(
        &program,
        Grid::linear(1),
        &mut [
            Arg::Write(out),
            Arg::Read(query),
            Arg::Read(key),
            Arg::Read(value),
            Arg::Read(q_off),
            Arg::Read(k_off),
            Arg::Integer(batch),
            Arg::Integer(q_tokens),
            Arg::Integer(kv_tokens),
            Arg::Integer(max_q_len),
            Arg::Integer(q_heads),
            Arg::Integer(kv_heads),
            Arg::Integer(head_dim),
            Arg::Integer(q_st),
            Arg::Integer(q_sh),
            Arg::Integer(kv_st),
            Arg::Integer(kv_sh),
            Arg::Integer(o_st),
            Arg::Integer(o_sh),
            Arg::Float(scale),
            Arg::Integer(usize::from(causal)),
            Arg::Integer(dtype_q),
            Arg::Integer(dtype_kv),
            Arg::Integer(dtype_o),
        ],
    )
}

/// Launches cuDNN convolution (`uniserve_conv_call`, 35 positional fields) for 1D or 3D ops.
#[allow(clippy::too_many_arguments)]
fn launch_conv(
    input: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    out: &mut Tensor,
    kernel: [usize; 3],
    stride: [usize; 3],
    padding: [usize; 3],
    dilation: [usize; 3],
    groups: usize,
    transposed: bool,
    tf32: bool,
) -> Result<()> {
    let in_shape = input.shape();
    let w_shape = weight.shape();
    let o_shape = out.shape();
    let rank = in_shape.len().saturating_sub(2);
    if !matches!(rank, 1 | 3) || w_shape.len() != rank + 2 || o_shape.len() != rank + 2 {
        return Err(Error::new(format!(
            "conv expects 1D (3D tensor) or 3D (5D tensor) shapes, got {in_shape:?} and {w_shape:?}"
        )));
    }
    let pad5 = |dims: &[usize]| -> [usize; 5] {
        let mut arr = [1usize; 5];
        for (dst, &src) in arr.iter_mut().zip(dims) {
            *dst = src;
        }
        arr
    };
    let in5 = pad5(&in_shape);
    let w5 = pad5(&w_shape);
    let o5 = pad5(&o_shape);
    let channels_last = is_channels_last(&in_shape, &input.strides());
    let constants: [Constant; 3] = [
        ("UNISERVE_CONV_INPUT", Value::Text(cudnn_data_type(input.dtype())?)),
        ("UNISERVE_CONV_WEIGHT", Value::Text(cudnn_data_type(weight.dtype())?)),
        ("UNISERVE_CONV_OUTPUT", Value::Text(cudnn_data_type(out.dtype())?)),
    ];
    let program = compute::module(CONV_SOURCE, &constants)?;
    let has_bias = bias.handle() != 0;
    let mut args = vec![Arg::Write(out), Arg::Read(input), Arg::Read(weight)];
    if has_bias {
        args.push(Arg::Read(bias));
    } else {
        args.push(Arg::Integer(0));
    }
    for dim in in5 {
        args.push(Arg::Integer(dim));
    }
    for dim in w5 {
        args.push(Arg::Integer(dim));
    }
    for dim in o5 {
        args.push(Arg::Integer(dim));
    }
    for v in kernel {
        args.push(Arg::Integer(v));
    }
    for v in stride {
        args.push(Arg::Integer(v));
    }
    for v in padding {
        args.push(Arg::Integer(v));
    }
    for v in dilation {
        args.push(Arg::Integer(v));
    }
    args.push(Arg::Integer(groups));
    args.push(Arg::Integer(usize::from(transposed)));
    args.push(Arg::Integer(usize::from(tf32 && input.dtype() == DType::F32)));
    args.push(Arg::Integer(usize::from(channels_last)));
    compute::launch(&program, Grid::linear(1), &mut args)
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
        // `elementwise_unary.py` spells exact GELU as `"gelu_erf"` and tanh approx as `"gelu"`.
        *a.out = launch_unary_tag(a.x, "gelu_erf", &[])?;
        Ok(())
    }
}

struct BuiltinGeluTanh;
impl Kernel<GeluTanh> for BuiltinGeluTanh {
    fn launch(&self, a: GeluTanhArgs<'_>) -> Result<()> {
        *a.out = launch_unary_tag(a.x, "gelu", &[])?;
        Ok(())
    }
}

struct BuiltinClamp;
impl Kernel<Clamp> for BuiltinClamp {
    fn launch(&self, a: ClampArgs<'_>) -> Result<()> {
        let dtype = a.x.dtype();
        let mut low_t = Tensor::temporary(&[1], dtype);
        launch_fill(&mut low_t, a.low)?;
        let clamped_low = launch_binary(a.x, &low_t, binary::MAXIMUM)?;
        let mut high_t = Tensor::temporary(&[1], dtype);
        launch_fill(&mut high_t, a.high)?;
        *a.out = launch_binary(&clamped_low, &high_t, binary::MINIMUM)?;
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
            let tile = row_tile(columns);
            let has_bias = a.bias.handle() != 0;
            let bias_ref = if has_bias { a.bias } else { a.weight };
            let constants: [Constant; 11] = [
                ("x_ptr", ptr_unaligned(a.x.dtype())),
                ("weight_ptr", ptr_unaligned(a.weight.dtype())),
                ("bias_ptr", ptr_unaligned(bias_ref.dtype())),
                ("out_ptr", ptr_unaligned(out.dtype())),
                ("columns", I32_ARG),
                ("eps", F32_ARG),
                ("has_bias", I32_ARG),
                ("BLOCK", Value::from(tile)),
                ("HAS_BIAS", Value::Bool(has_bias)),
                ("PDL", Value::Bool(false)),
                ("num_warps", Value::Integer(row_warps(tile))),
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
        let dtype = a.x.dtype();
        let mut out = Tensor::temporary(&shape, dtype);
        if num_rows > 0 && columns > 0 {
            let block = columns.next_power_of_two();
            let shift_stride = row_stride(a.shift);
            let scale_stride = row_stride(a.scale);
            let warps = if columns >= 2048 { 8 } else { 4 };
            let constants: [Constant; 21] = [
                ("hidden_ptr", ptr(dtype)),
                ("update_ptr", ptr(dtype)),
                ("gate_ptr", ptr(dtype)),
                ("weight_ptr", ptr(a.weight.dtype())),
                ("shift_ptr", ptr(a.shift.dtype())),
                ("scale_ptr", ptr(a.scale.dtype())),
                ("row_indices_ptr", ptr(a.rows.dtype())),
                ("output_ptr", ptr(out.dtype())),
                ("output_scale_ptr", F32_PTR_UNALIGNED),
                ("retain_ptr", ptr(out.dtype())),
                ("gate_row_stride", extent(0)),
                ("shift_row_stride", extent(shift_stride)),
                ("scale_row_stride", extent(scale_stride)),
                ("WIDTH", Value::from(columns)),
                ("BLOCK", Value::from(block)),
                ("EPS", Value::from(a.eps)),
                ("HAS_UPDATE", Value::Bool(false)),
                ("FP8_OUTPUT", Value::Bool(false)),
                ("RETAIN", Value::Bool(false)),
                ("num_warps", Value::Integer(warps)),
                ("enable_fp_fusion", Value::Bool(false)),
            ];
            let program = compute::module(MODULATED_RMS_NORM_SOURCE, &constants)?;
            compute::launch(
                &program,
                Grid::linear(num_rows),
                &mut [
                    Arg::Read(a.x),
                    Arg::Read(a.x),
                    Arg::Read(a.shift),
                    Arg::Read(a.weight),
                    Arg::Read(a.shift),
                    Arg::Read(a.scale),
                    Arg::Read(a.rows),
                    Arg::Write(&mut out),
                    Arg::Read(a.weight),
                    Arg::Read(a.x),
                    Arg::Integer(0),
                    Arg::Integer(shift_stride),
                    Arg::Integer(scale_stride),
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
        let dtype = a.hidden.dtype();
        let mut residual = Tensor::temporary(&shape, dtype);
        let mut normalized = Tensor::temporary(&shape, dtype);
        if num_rows > 0 && columns > 0 {
            // `_modulated_rms_kernel` with `HAS_UPDATE = true` reads `update_ptr`, adds
            // `gate * update` onto `hidden`, and stores the residual back into `update_ptr`.
            launch_copy_strided(a.update, &mut residual)?;
            let block = columns.next_power_of_two();
            let gate_stride = row_stride(a.gate);
            let shift_stride = row_stride(a.shift);
            let scale_stride = row_stride(a.scale);
            let warps = if columns >= 2048 { 8 } else { 4 };
            let constants: [Constant; 21] = [
                ("hidden_ptr", ptr(dtype)),
                ("update_ptr", ptr(dtype)),
                ("gate_ptr", ptr(a.gate.dtype())),
                ("weight_ptr", ptr(a.weight.dtype())),
                ("shift_ptr", ptr(a.shift.dtype())),
                ("scale_ptr", ptr(a.scale.dtype())),
                ("row_indices_ptr", ptr(a.rows.dtype())),
                ("output_ptr", ptr(normalized.dtype())),
                ("output_scale_ptr", F32_PTR_UNALIGNED),
                ("retain_ptr", ptr(normalized.dtype())),
                ("gate_row_stride", extent(gate_stride)),
                ("shift_row_stride", extent(shift_stride)),
                ("scale_row_stride", extent(scale_stride)),
                ("WIDTH", Value::from(columns)),
                ("BLOCK", Value::from(block)),
                ("EPS", Value::from(a.eps)),
                ("HAS_UPDATE", Value::Bool(true)),
                ("FP8_OUTPUT", Value::Bool(false)),
                ("RETAIN", Value::Bool(false)),
                ("num_warps", Value::Integer(warps)),
                ("enable_fp_fusion", Value::Bool(false)),
            ];
            let program = compute::module(MODULATED_RMS_NORM_SOURCE, &constants)?;
            compute::launch(
                &program,
                Grid::linear(num_rows),
                &mut [
                    Arg::Read(a.hidden),
                    Arg::Write(&mut residual),
                    Arg::Read(a.gate),
                    Arg::Read(a.weight),
                    Arg::Read(a.shift),
                    Arg::Read(a.scale),
                    Arg::Read(a.rows),
                    Arg::Write(&mut normalized),
                    Arg::Read(a.weight),
                    Arg::Read(a.hidden),
                    Arg::Integer(gate_stride),
                    Arg::Integer(shift_stride),
                    Arg::Integer(scale_stride),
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
        launch_dense_attention(
            a.query,
            a.key,
            a.value,
            Some((a.query_offsets, a.key_offsets)),
            a.max_seqlen_q,
            a.scale,
            a.causal != 0,
            &mut out,
        )?;
        *a.out = out;
        Ok(())
    }
}

struct BuiltinDenseAttention;
impl Kernel<DenseAttention> for BuiltinDenseAttention {
    fn launch(&self, a: DenseAttentionArgs<'_>) -> Result<()> {
        let mut out = a.query.like();
        launch_dense_attention(
            a.query,
            a.key,
            a.value,
            None,
            0,
            a.scale,
            a.causal != 0,
            &mut out,
        )?;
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
                ("positions", ptr_unaligned(a.positions.dtype())),
                ("frequencies", ptr_unaligned(a.inv_freq.dtype())),
                ("cosine", ptr_unaligned(cos.dtype())),
                ("sine", ptr_unaligned(sin.dtype())),
                ("total", U64_ARG),
                ("columns", U32_ARG),
                ("scale", F32_ARG),
            ];
            if sectioned {
                constants.extend([
                    ("axes", U32_ARG),
                    ("section_0", U32_ARG),
                    ("section_1", U32_ARG),
                    ("section_2", U32_ARG),
                    ("section_3", U32_ARG),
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
        // Flow-matching Euler step (`crates/nn/src/diffusion.rs`):
        // `out = sample + velocity * (sigma - sigma_next)` accumulated in FP32.
        let mut out = Tensor::temporary(&a.sample.shape(), a.sample.dtype());
        launch_copy_strided(a.sample, &mut out)?;
        launch_scaled_add(&mut out, a.velocity, a.sigma - a.sigma_next, 1.0)?;
        *a.out = out;
        Ok(())
    }
}

struct BuiltinScaleNoise;
impl Kernel<ScaleNoise> for BuiltinScaleNoise {
    fn launch(&self, a: ScaleNoiseArgs<'_>) -> Result<()> {
        // Flow-matching initial noise scaling (`crates/nn/src/diffusion.rs`):
        // `out = sample + sample * (sigma - 1.0)` accumulated in FP32.
        let mut out = Tensor::temporary(&a.sample.shape(), a.sample.dtype());
        launch_copy_strided(a.sample, &mut out)?;
        launch_scaled_add(&mut out, a.sample, a.sigma - 1.0, 1.0)?;
        *a.out = out;
        Ok(())
    }
}

struct BuiltinAddNoise;
impl Kernel<AddNoise> for BuiltinAddNoise {
    fn launch(&self, a: AddNoiseArgs<'_>) -> Result<()> {
        // Flow-matching noising (`crates/nn/src/diffusion.rs`):
        // `out = t * sample + (1 - t) * noise` accumulated in FP32.
        let mut out = Tensor::temporary(&a.sample.shape(), a.sample.dtype());
        launch_copy_strided(a.sample, &mut out)?;
        launch_scaled_add(&mut out, a.noise, 1.0 - a.t, a.t)?;
        *a.out = out;
        Ok(())
    }
}

struct BuiltinVsaPrepareTiles;
impl Kernel<VsaPrepareTiles> for BuiltinVsaPrepareTiles {
    fn launch(&self, a: VsaPrepareTilesArgs<'_>) -> Result<()> {
        let q_shape = a.query.shape();
        if q_shape.len() != 3 {
            return Err(Error::new(format!(
                "vsa_prepare_tiles expects 3D [rows, heads, width], got {q_shape:?}"
            )));
        }
        let (num_rows, heads, width) = (q_shape[0], q_shape[1], q_shape[2]);
        let tiles = a.sizes.len();
        let pooled = Tensor::temporary(&[3, tiles, heads, width], DType::F32);
        if num_rows > 0 && tiles > 0 && heads > 0 {
            let dtype = a.query.dtype();
            let norm = a.query_gain.handle() != 0;
            let q_strides = a.query.strides();
            let k_strides = a.key.strides();
            let v_strides = a.value.strides();
            let pair = |s: &[usize]| Value::List(vec![s[0] as i64, s[1] as i64]);
            let row_only = |s: &[usize]| Value::List(vec![s[0] as i64, 0]);
            let factor_stride = if norm { row_stride(a.cos) } else { 0 };
            let mut pq = pooled.narrow(0, 0, 1)?;
            let mut pk = pooled.narrow(0, 1, 1)?;
            let mut pv = pooled.narrow(0, 2, 1)?;

            let constants: [Constant; 26] = [
                ("query", ptr(dtype)),
                ("key", ptr(dtype)),
                ("value", ptr(dtype)),
                ("query_weight", ptr(dtype)),
                ("key_weight", ptr(dtype)),
                ("cosine", F32_PTR),
                ("sine", F32_PTR),
                ("variable_block_sizes", I32_PTR),
                ("pooled_query", F32_PTR),
                ("pooled_key", F32_PTR),
                ("pooled_value", F32_PTR),
                ("QUERY_STRIDES", pair(&q_strides)),
                ("KEY_STRIDES", pair(&k_strides)),
                ("VALUE_STRIDES", pair(&v_strides)),
                ("QUERY_ROWS", row_only(&q_strides)),
                ("KEY_ROWS", row_only(&k_strides)),
                ("FACTOR_STRIDE", Value::from(factor_stride)),
                ("HEADS", Value::from(heads)),
                ("DIM", Value::from(width)),
                ("ROTATED", Value::from(a.rotated)),
                ("EPS", Value::from(a.eps)),
                ("TILE", Value::from(a.tile_rows)),
                ("BLOCK", Value::from(VSA_BLOCK_ROWS)),
                ("NORM", Value::Bool(norm)),
                ("num_warps", Value::Integer(2)),
                ("enable_fp_fusion", Value::Bool(false)),
            ];
            let program = compute::module(VSA_PREPARE_SOURCE, &constants)?;
            let q_gain = if norm { a.query_gain } else { a.sizes };
            let k_gain = if norm { a.key_gain } else { a.sizes };
            let cos = if norm { a.cos } else { a.sizes };
            let sin = if norm { a.sin } else { a.sizes };
            compute::launch(
                &program,
                Grid::new([tiles, heads, 1]),
                &mut [
                    Arg::Write(a.query),
                    Arg::Write(a.key),
                    Arg::Write(a.value),
                    Arg::Read(q_gain),
                    Arg::Read(k_gain),
                    Arg::Read(cos),
                    Arg::Read(sin),
                    Arg::Read(a.sizes),
                    Arg::Write(&mut pq),
                    Arg::Write(&mut pk),
                    Arg::Write(&mut pv),
                ],
            )?;
        }
        *a.pooled = pooled;
        Ok(())
    }
}

struct BuiltinVsaScores;
impl Kernel<VsaScores> for BuiltinVsaScores {
    fn launch(&self, a: VsaScoresArgs<'_>) -> Result<()> {
        const POOLED_QUERIES: usize = 16;
        const SCORE_KEY_TILES: i64 = 32;

        let q_shape = a.pooled_query.shape();
        let k_shape = a.pooled_key.shape();
        if q_shape.len() != 3 || k_shape.len() != 3 {
            return Err(Error::new(format!(
                "vsa_scores expects 3D [tiles, heads, width], got {q_shape:?} and {k_shape:?}"
            )));
        }
        let (q_tiles, heads, width) = (q_shape[0], q_shape[1], q_shape[2]);
        let k_tiles = k_shape[0];
        let mut out = Tensor::temporary(&[heads, q_tiles, k_tiles], DType::F32);
        if q_tiles > 0 && k_tiles > 0 && heads > 0 && width > 0 {
            let block = width.next_power_of_two();
            let warps = if block >= 1024 { 8 } else { 4 };
            let constants: [Constant; 11] = [
                ("query_ptr", F32_PTR_UNALIGNED),
                ("key_ptr", F32_PTR_UNALIGNED),
                ("out_ptr", F32_PTR_UNALIGNED),
                ("query_tiles", I32_ARG),
                ("key_tiles", I32_ARG),
                ("WIDTH", Value::from(width)),
                ("BLOCK", Value::from(block)),
                ("KEY_TILES", Value::Integer(SCORE_KEY_TILES)),
                ("QUERIES", Value::from(POOLED_QUERIES)),
                ("PDL", Value::Bool(false)),
                ("num_warps", Value::Integer(warps)),
            ];
            let program = compute::module(VSA_SCORES_SOURCE, &constants)?;
            compute::launch(
                &program,
                Grid::new([q_tiles.div_ceil(POOLED_QUERIES), heads, 1]),
                &mut [
                    Arg::Read(a.pooled_query),
                    Arg::Read(a.pooled_key),
                    Arg::Write(&mut out),
                    Arg::Integer(q_tiles),
                    Arg::Integer(k_tiles),
                ],
            )?;
        }
        *a.out = out;
        Ok(())
    }
}

struct BuiltinVsaSelectTiles;
impl Kernel<VsaSelectTiles> for BuiltinVsaSelectTiles {
    fn launch(&self, a: VsaSelectTilesArgs<'_>) -> Result<()> {
        const SELECT_FLOOR: usize = 256;

        let s_shape = a.scores.shape();
        if s_shape.len() != 3 {
            return Err(Error::new(format!(
                "vsa_select_tiles expects 3D [heads, q_tiles, tiles], got {s_shape:?}"
            )));
        }
        let (heads, q_tiles, k_tiles) = (s_shape[0], s_shape[1], s_shape[2]);
        let mut indices = Tensor::temporary(&[heads, q_tiles, k_tiles], DType::U32);
        let mut counts = Tensor::temporary(&[heads, q_tiles], DType::U32);
        if heads > 0 && q_tiles > 0 && k_tiles > 0 {
            let block = k_tiles.max(SELECT_FLOOR).next_power_of_two();
            let constants: [Constant; 11] = [
                ("scores", F32_PTR_UNALIGNED),
                ("tile_segments", I32_PTR_UNALIGNED),
                ("variable_block_sizes", I32_PTR_UNALIGNED),
                ("segment_keep", I32_PTR_UNALIGNED),
                ("indices", I32_PTR_UNALIGNED),
                ("counts", I32_PTR_UNALIGNED),
                ("query_tiles", I32_ARG),
                ("tiles", I32_ARG),
                ("query_offset", I32_ARG),
                ("block", Value::from(block)),
                ("num_warps", Value::Integer(4)),
            ];
            let program = compute::module(VSA_SELECT_SOURCE, &constants)?;
            compute::launch(
                &program,
                Grid::new([q_tiles, heads, 1]),
                &mut [
                    Arg::Read(a.scores),
                    Arg::Read(a.segments),
                    Arg::Read(a.sizes),
                    Arg::Read(a.keep),
                    Arg::Write(&mut indices),
                    Arg::Write(&mut counts),
                    Arg::Integer(q_tiles),
                    Arg::Integer(k_tiles),
                    Arg::Integer(a.query_offset),
                ],
            )?;
        }
        *a.indices = indices;
        *a.counts = counts;
        Ok(())
    }
}

struct BuiltinSparseAttention;
impl Kernel<SparseAttention> for BuiltinSparseAttention {
    fn launch(&self, a: SparseAttentionArgs<'_>) -> Result<()> {
        let dtype = dtype_of(a.dtype)?;
        let q_shape = a.query.shape();
        let k_shape = a.key.shape();
        let idx_shape = a.indices.shape();
        if q_shape.len() != 3 || k_shape.len() != 3 || idx_shape.len() != 3 {
            return Err(Error::new(format!(
                "sparse_attention expects 3D query/key/indices, got {q_shape:?}, {k_shape:?}, {idx_shape:?}"
            )));
        }
        let (query_rows, heads, head_dim) = (q_shape[0], q_shape[1], q_shape[2]);
        let key_rows = k_shape[0];
        let selected = idx_shape[2];
        let mut out = Tensor::temporary(&q_shape, dtype);
        if query_rows > 0 && key_rows > 0 && heads > 0 {
            let (q_rs, q_hs) = attention_strides(a.query)?;
            let (o_rs, o_hs) = attention_strides(&out)?;
            let (k_rs, k_hs) = attention_strides(a.key)?;
            let (v_rs, v_hs) = attention_strides(a.value)?;
            let scale = (head_dim as f32).sqrt().recip();
            let q_dtype_code = native_dtype_code(a.query.dtype());
            let out_dtype_code = native_dtype_code(out.dtype());
            let constants: [Constant; 1] = [("block", Value::from(a.tile_rows))];
            let program = compute::module(SPARSE_ATTENTION_SOURCE, &constants)?;
            compute::launch(
                &program,
                Grid::linear(1),
                &mut [
                    Arg::Read(a.query),
                    Arg::Read(a.key),
                    Arg::Read(a.value),
                    Arg::Write(&mut out),
                    Arg::Integer(0),
                    Arg::Read(a.indices),
                    Arg::Read(a.counts),
                    Arg::Read(a.sizes),
                    Arg::Integer(heads),
                    Arg::Integer(query_rows),
                    Arg::Integer(key_rows),
                    Arg::Integer(q_rs),
                    Arg::Integer(q_hs),
                    Arg::Integer(o_rs),
                    Arg::Integer(o_hs),
                    Arg::Integer(k_rs),
                    Arg::Integer(k_hs),
                    Arg::Integer(v_rs),
                    Arg::Integer(v_hs),
                    Arg::Integer(selected),
                    Arg::Integer(head_dim),
                    Arg::Integer(q_dtype_code),
                    Arg::Integer(out_dtype_code),
                    Arg::Float(scale),
                ],
            )?;
        }
        *a.out = out;
        Ok(())
    }
}

struct BuiltinVsaZeroPadding;
impl Kernel<VsaZeroPadding> for BuiltinVsaZeroPadding {
    fn launch(&self, a: VsaZeroPaddingArgs<'_>) -> Result<()> {
        let shape = a.values.shape();
        if shape.len() != 3 {
            return Err(Error::new(format!(
                "vsa_zero_padding expects 3D [rows, heads, width], got {shape:?}"
            )));
        }
        let (num_rows, heads, width) = (shape[0], shape[1], shape[2]);
        let tiles = a.sizes.len();
        if num_rows == 0 || tiles == 0 || a.tile_rows == 0 {
            return Ok(());
        }
        let strides = a.values.strides();
        let constants: [Constant; 9] = [
            ("values", ptr_unaligned(a.values.dtype())),
            ("variable_block_sizes", I32_PTR_UNALIGNED),
            ("stride_row", I32_ARG),
            ("stride_head", I32_ARG),
            ("heads", Value::from(heads)),
            ("tile_rows", Value::from(a.tile_rows)),
            ("width", Value::from(width)),
            ("block_rows", Value::from(VSA_BLOCK_ROWS)),
            ("num_warps", Value::Integer(4)),
        ];
        let program = compute::module(VSA_ZERO_SOURCE, &constants)?;
        compute::launch(
            &program,
            Grid::new([tiles, a.tile_rows / VSA_BLOCK_ROWS, 1]),
            &mut [
                Arg::Write(a.values),
                Arg::Read(a.sizes),
                Arg::Integer(strides[0]),
                Arg::Integer(strides[1]),
            ],
        )
    }
}

struct BuiltinVsaCompressPooled;
impl Kernel<VsaCompressPooled> for BuiltinVsaCompressPooled {
    fn launch(&self, a: VsaCompressPooledArgs<'_>) -> Result<()> {
        const POOLED_QUERIES: usize = 16;
        const COMPRESS_KEY_TILES: i64 = 64;

        let dtype = dtype_of(a.dtype)?;
        let s_shape = a.scores.shape();
        let v_shape = a.values.shape();
        if s_shape.len() != 3 || v_shape.len() != 3 {
            return Err(Error::new(format!(
                "vsa_compress_pooled expects 3D scores and values, got {s_shape:?} and {v_shape:?}"
            )));
        }
        let (heads, q_tiles, k_tiles) = (s_shape[0], s_shape[1], s_shape[2]);
        let width = v_shape[2];
        let mut out = Tensor::temporary(&[heads, q_tiles, width], dtype);
        if heads > 0 && q_tiles > 0 && k_tiles > 0 && width > 0 {
            let block = width.next_power_of_two();
            let constants: [Constant; 13] = [
                ("scores_ptr", F32_PTR_UNALIGNED),
                ("values_ptr", F32_PTR_UNALIGNED),
                ("sizes_ptr", I32_PTR_UNALIGNED),
                ("out_ptr", ptr_unaligned(dtype)),
                ("query_tiles", I32_ARG),
                ("tiles", I32_ARG),
                ("HEADS", Value::from(heads)),
                ("WIDTH", Value::from(width)),
                ("BLOCK", Value::from(block)),
                ("QUERIES", Value::from(POOLED_QUERIES)),
                ("KEYS", Value::Integer(COMPRESS_KEY_TILES)),
                ("PDL", Value::Bool(false)),
                ("num_warps", Value::Integer(4)),
            ];
            let program = compute::module(VSA_COMPRESS_SOURCE, &constants)?;
            compute::launch(
                &program,
                Grid::new([q_tiles.div_ceil(POOLED_QUERIES), heads, 1]),
                &mut [
                    Arg::Read(a.scores),
                    Arg::Read(a.values),
                    Arg::Read(a.sizes),
                    Arg::Write(&mut out),
                    Arg::Integer(q_tiles),
                    Arg::Integer(k_tiles),
                ],
            )?;
        }
        *a.out = out;
        Ok(())
    }
}

struct BuiltinVsaAddGatedTiles;
impl Kernel<VsaAddGatedTiles> for BuiltinVsaAddGatedTiles {
    fn launch(&self, a: VsaAddGatedTilesArgs<'_>) -> Result<()> {
        let shape = a.fine.shape();
        if shape.len() != 3 {
            return Err(Error::new(format!(
                "vsa_add_gated_tiles expects 3D [rows, heads, width], got {shape:?}"
            )));
        }
        let (num_rows, heads, width) = (shape[0], shape[1], shape[2]);
        if num_rows == 0 || heads == 0 || width == 0 {
            return Ok(());
        }
        let dtype = a.fine.dtype();
        let out_s = a.fine.strides();
        let gate_s = a.gate.strides();
        let comp_s = a.compressed.strides();
        let constants: [Constant; 14] = [
            ("output", ptr_unaligned(dtype)),
            ("compressed", ptr_unaligned(dtype)),
            ("gate", ptr_unaligned(dtype)),
            ("output_stride_row", I32_ARG),
            ("output_stride_head", I32_ARG),
            ("gate_stride_row", I32_ARG),
            ("gate_stride_head", I32_ARG),
            ("compressed_stride_head", I32_ARG),
            ("compressed_stride_tile", I32_ARG),
            ("tile_rows", Value::from(a.tile_rows)),
            ("width", Value::from(width)),
            ("block_rows", Value::from(VSA_BLOCK_ROWS)),
            ("num_warps", Value::Integer(4)),
            ("enable_fp_fusion", Value::Bool(false)),
        ];
        let program = compute::module(VSA_ADD_GATED_SOURCE, &constants)?;
        compute::launch(
            &program,
            Grid::new([num_rows / VSA_BLOCK_ROWS, heads, 1]),
            &mut [
                Arg::Write(a.fine),
                Arg::Read(a.compressed),
                Arg::Read(a.gate),
                Arg::Integer(out_s[0]),
                Arg::Integer(out_s[1]),
                Arg::Integer(gate_s[0]),
                Arg::Integer(gate_s[1]),
                Arg::Integer(comp_s[0]),
                Arg::Integer(comp_s[1]),
            ],
        )
    }
}

struct BuiltinVsaComposeGatedRows;
impl Kernel<VsaComposeGatedRows> for BuiltinVsaComposeGatedRows {
    fn launch(&self, a: VsaComposeGatedRowsArgs<'_>) -> Result<()> {
        let fine_shape = a.fine.shape();
        if fine_shape.len() != 3 || a.members == 0 {
            return Err(Error::new(format!(
                "vsa_compose_gated_rows expects 3D fine rows and members > 0, got {fine_shape:?}, members={}",
                a.members
            )));
        }
        let (total_rows, heads, width) = (fine_shape[0], fine_shape[1], fine_shape[2]);
        let owner_rows = total_rows / a.members;
        let dtype = a.fine.dtype();
        let mut out = Tensor::temporary(&[a.members, a.count, heads, width], dtype);
        if a.count > 0 && heads > 0 && width > 0 {
            let fine_s = a.fine.strides();
            let gate_s = a.gate.strides();
            let comp_s = a.compressed.strides();
            let slots: Vec<i64> = (0..a.members as i64).collect();
            let aligned_i64 = Value::Type {
                name: "i64",
                aligned: true,
            };
            let constants: [Constant; 20] = [
                ("output", ptr(dtype)),
                ("fine", ptr(dtype)),
                ("compressed", ptr(dtype)),
                ("gate", ptr(dtype)),
                ("fine_stride_row", extent(fine_s[0])),
                ("fine_stride_head", extent(fine_s[1])),
                ("gate_stride_row", extent(gate_s[0])),
                ("gate_stride_head", extent(gate_s[1])),
                ("compressed_stride_head", extent(comp_s[0])),
                ("compressed_stride_tile", extent(comp_s[1])),
                ("owner_rows", aligned_i64.clone()),
                ("start", aligned_i64.clone()),
                ("count", aligned_i64),
                ("heads", Value::from(heads)),
                ("tile_rows", Value::from(a.tile_rows)),
                ("width", Value::from(width)),
                ("block_rows", Value::from(VSA_BLOCK_ROWS)),
                ("slots", Value::List(slots)),
                ("num_warps", Value::Integer(4)),
                ("enable_fp_fusion", Value::Bool(false)),
            ];
            let program = compute::module(VSA_COMPOSE_SOURCE, &constants)?;
            compute::launch(
                &program,
                Grid::new([a.count / VSA_BLOCK_ROWS, heads, a.members]),
                &mut [
                    Arg::Write(&mut out),
                    Arg::Read(a.fine),
                    Arg::Read(a.compressed),
                    Arg::Read(a.gate),
                    Arg::Integer(fine_s[0]),
                    Arg::Integer(fine_s[1]),
                    Arg::Integer(gate_s[0]),
                    Arg::Integer(gate_s[1]),
                    Arg::Integer(comp_s[0]),
                    Arg::Integer(comp_s[1]),
                    Arg::Integer(owner_rows),
                    Arg::Integer(a.first),
                    Arg::Integer(a.count),
                ],
            )?;
        }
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
            let tile = row_tile(columns);
            let constants: [Constant; 10] = [
                ("x_ptr", ptr(a.x.dtype())),
                ("w_ptr", ptr(a.weight.dtype())),
                ("y_ptr", ptr(target)),
                ("columns", extent(columns)),
                ("eps", F32_ARG),
                ("BLOCK", Value::from(tile)),
                ("PDL", Value::Bool(false)),
                ("CENTRED", Value::Bool(false)),
                ("GROUPS", Value::from(1usize)),
                ("num_warps", Value::Integer(row_warps(tile))),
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
        let dtype = a.hidden.dtype();
        let activation = a.update.dtype();
        let mut residual = Tensor::temporary(&shape, dtype);
        let mut normalized = Tensor::temporary(&shape, activation);
        if num_rows > 0 && columns > 0 {
            launch_copy_strided(a.hidden, &mut residual)?;
            let scale_width = numel(&a.scale.shape());
            let tile = row_tile(columns);
            let warps = if columns >= 2048 { 8 } else { 4 };
            let constants: [Constant; 13] = [
                ("hidden_ptr", ptr_unaligned(dtype)),
                ("update_ptr", ptr_unaligned(activation)),
                ("update_bias_ptr", ptr_unaligned(dtype)),
                ("scale_ptr", ptr_unaligned(a.scale.dtype())),
                ("weight_ptr", ptr_unaligned(a.weight.dtype())),
                ("output_ptr", ptr_unaligned(activation)),
                ("eps", F32_ARG),
                ("scale_width", U32_ARG),
                ("HAS_UPDATE_BIAS", Value::Bool(false)),
                ("WIDTH", Value::from(columns)),
                ("BLOCK", Value::from(tile)),
                ("num_warps", Value::Integer(warps)),
                ("enable_fp_fusion", Value::Bool(false)),
            ];
            let program = compute::module(SCALED_RESIDUAL_RMS_SOURCE, &constants)?;
            compute::launch(
                &program,
                Grid::linear(num_rows),
                &mut [
                    Arg::Write(&mut residual),
                    Arg::Read(a.update),
                    Arg::Read(a.hidden),
                    Arg::Read(a.scale),
                    Arg::Read(a.weight),
                    Arg::Write(&mut normalized),
                    Arg::Float(a.eps),
                    Arg::Integer(scale_width),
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
        let dtype = a.hidden.dtype();
        let activation = a.update.dtype();
        let mut out = Tensor::temporary(&shape, activation);
        if num_rows > 0 && columns > 0 {
            let scale_width = numel(&a.scale.shape());
            let tile = row_tile(columns);
            let warps = if columns >= 2048 { 8 } else { 4 };
            let constants: [Constant; 14] = [
                ("hidden_ptr", ptr_unaligned(dtype)),
                ("update_ptr", ptr_unaligned(activation)),
                ("update_bias_ptr", ptr_unaligned(dtype)),
                ("scale_ptr", ptr_unaligned(a.scale.dtype())),
                ("weight_ptr", ptr_unaligned(a.weight.dtype())),
                ("bias_ptr", ptr_unaligned(a.bias.dtype())),
                ("output_ptr", ptr_unaligned(activation)),
                ("eps", F32_ARG),
                ("scale_width", U32_ARG),
                ("HAS_UPDATE_BIAS", Value::Bool(false)),
                ("WIDTH", Value::from(columns)),
                ("BLOCK", Value::from(tile)),
                ("num_warps", Value::Integer(warps)),
                ("enable_fp_fusion", Value::Bool(false)),
            ];
            let program = compute::module(SCALED_RESIDUAL_LN_SOURCE, &constants)?;
            compute::launch(
                &program,
                Grid::linear(num_rows),
                &mut [
                    Arg::Read(a.hidden),
                    Arg::Read(a.update),
                    Arg::Read(a.hidden),
                    Arg::Read(a.scale),
                    Arg::Read(a.weight),
                    Arg::Read(a.bias),
                    Arg::Write(&mut out),
                    Arg::Float(a.eps),
                    Arg::Integer(scale_width),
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
        const PACKED_BLOCK: usize = 4096;

        let mut shape = a.value_gate.shape();
        if let Some(last) = shape.last_mut() {
            *last /= 2;
        }
        let dtype = a.value_gate.dtype();
        let mut out = Tensor::temporary(&shape, dtype);
        let num_rows = rows(&shape);
        let width = cols(&shape);
        let elements = num_rows * width;
        if elements > 0 {
            let stride = row_stride(a.value_gate);
            let whole = width.is_multiple_of(16) && stride.is_multiple_of(16);
            let word = Value::Type {
                name: "i32",
                aligned: whole,
            };
            let constants: [Constant; 11] = [
                ("value_gate_ptr", ptr_unaligned(dtype)),
                ("bias_ptr", ptr_unaligned(dtype)),
                ("output_ptr", ptr_unaligned(dtype)),
                ("partials_ptr", F32_PTR_UNALIGNED),
                ("elements", word.clone()),
                ("input_row_stride", word),
                ("width", Value::from(width)),
                ("HAS_BIAS", Value::Bool(false)),
                ("RETURN_ABSMAX", Value::Bool(false)),
                ("BLOCK", Value::from(PACKED_BLOCK)),
                ("num_warps", Value::Integer(8)),
            ];
            let program = compute::module(VALUE_FIRST_SWIGLU_SOURCE, &constants)?;
            compute::launch(
                &program,
                Grid::linear(elements.div_ceil(PACKED_BLOCK)),
                &mut [
                    Arg::Read(a.value_gate),
                    Arg::Read(a.value_gate),
                    Arg::Write(&mut out),
                    Arg::Read(a.value_gate),
                    Arg::Integer(elements),
                    Arg::Integer(stride),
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
        const QK_NORM_ROWS: usize = 16;

        let q_shape = a.query.shape();
        let k_shape = a.key.shape();
        if q_shape.len() != 3 || k_shape.len() != 3 {
            return Err(Error::new(format!(
                "qk_rms_rope expects 3D [tokens, heads, head_dim], got {q_shape:?} and {k_shape:?}"
            )));
        }
        let (tokens, q_heads, head_dim) = (q_shape[0], q_shape[1], q_shape[2]);
        let k_heads = k_shape[1];
        if tokens == 0 {
            return Ok(());
        }
        let pairs = a.cos.width();
        let rotated = 2 * pairs;
        if rotated == 0 || rotated > head_dim {
            return Err(Error::new(format!(
                "qk_rms_rope: rotated width {rotated} does not fit head_dim {head_dim}"
            )));
        }
        let narrowed = rotated != head_dim;
        let mut q_out = a.query.like();
        let mut k_out = a.key.like();

        let mut constants: Vec<Constant> = vec![
            ("query_ptr", ptr_unaligned(a.query.dtype())),
            ("key_ptr", ptr_unaligned(a.key.dtype())),
            ("cosine_ptr", ptr_unaligned(a.cos.dtype())),
            ("sine_ptr", ptr_unaligned(a.sin.dtype())),
            ("q_out_ptr", ptr_unaligned(q_out.dtype())),
            ("k_out_ptr", ptr_unaligned(k_out.dtype())),
            ("tokens", I64_ARG),
            ("epsilon", F32_ARG),
        ];
        if narrowed {
            constants.push(("rotated", U32_ARG));
        }
        constants.extend([
            ("Q_HEADS", Value::from(q_heads)),
            ("K_HEADS", Value::from(k_heads)),
            ("DIM", Value::from(head_dim)),
            ("ROTATED", Value::from(rotated)),
            ("PAIRS", Value::from((rotated / 2).next_power_of_two())),
            ("ROWS", Value::from(QK_NORM_ROWS)),
            ("INTERLEAVED", Value::Bool(false)),
            ("PDL", Value::Bool(false)),
            ("num_warps", Value::Integer(4)),
        ]);
        let source = if narrowed {
            QK_NORM_ROPE_UNWEIGHTED_NARROWED_SOURCE
        } else {
            QK_NORM_ROPE_UNWEIGHTED_SOURCE
        };
        let program = compute::module(source, &constants)?;
        let programs =
            (tokens * q_heads).div_ceil(QK_NORM_ROWS) + (tokens * k_heads).div_ceil(QK_NORM_ROWS);
        let mut arguments = vec![
            Arg::Read(a.query),
            Arg::Read(a.key),
            Arg::Read(a.cos),
            Arg::Read(a.sin),
            Arg::Write(&mut q_out),
            Arg::Write(&mut k_out),
            Arg::Integer(tokens),
            Arg::Float(a.eps),
        ];
        if narrowed {
            arguments.push(Arg::Integer(rotated));
        }
        compute::launch(&program, Grid::linear(programs), &mut arguments)?;
        base::copy(a.query.handle(), q_out.handle())?;
        base::copy(a.key.handle(), k_out.handle())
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
        const BLOCK: usize = 1024;

        let shape = a.rasters.shape();
        if shape.len() != 5 {
            return Err(Error::new(format!(
                "stitch_tiles expects 5D [tiles, channels, frames, tile_h, tile_w], got {shape:?}"
            )));
        }
        let (tiles, channels, frames, tile_h, tile_w) =
            (shape[0], shape[1], shape[2], shape[3], shape[4]);
        let row_ranges = parse_ranges(a.rows)?;
        let col_ranges = parse_ranges(a.columns)?;
        let height = row_ranges
            .iter()
            .map(|&(_, end)| end)
            .max()
            .unwrap_or(tile_h);
        let width = col_ranges
            .iter()
            .map(|&(_, end)| end)
            .max()
            .unwrap_or(tile_w);
        let tile_columns = col_ranges.len().max(1);
        let dtype = a.rasters.dtype();
        let mut out = Tensor::temporary(&[channels, frames, height, width], dtype);

        if tiles > 0 && channels > 0 && frames > 0 && height > 0 && width > 0 {
            // Reorder `[tiles, channels, frames, tile_h, tile_w]` to packed patch-1 tokens
            // `[tiles, frames, tile_h, tile_w, channels]` so `_tile_stitch_kernel` reads each
            // pixel directly with `PATCH_FRAMES = 1, PATCH_SIDE = 1`.
            let permuted = a.rasters.permute(&[0, 2, 3, 4, 1])?;
            let mut tokens =
                Tensor::temporary(&[tiles, frames, tile_h, tile_w, channels], dtype);
            launch_copy_strided(&permuted, &mut tokens)?;

            let row_table_host = Tensor::host(&axis_stitch_table(&row_ranges, height), &[height, 3])?;
            let row_table = Tensor::temporary(&[height, 3], DType::I32);
            base::copy(row_table.handle(), row_table_host.handle())?;

            let col_table_host = Tensor::host(&axis_stitch_table(&col_ranges, width), &[width, 3])?;
            let col_table = Tensor::temporary(&[width, 3], DType::I32);
            base::copy(col_table.handle(), col_table_host.handle())?;

            let out_strides = out.strides();
            let token_rows = frames * tile_h * tile_w;
            let constants: [Constant; 18] = [
                ("tokens_ptr", ptr_unaligned(dtype)),
                ("rows_ptr", I32_PTR_UNALIGNED),
                ("columns_ptr", I32_PTR_UNALIGNED),
                ("out_ptr", ptr_unaligned(dtype)),
                ("frames", U32_ARG),
                ("width", U32_ARG),
                ("out_stride0", I64_ARG),
                ("out_stride1", I64_ARG),
                ("out_stride2", I64_ARG),
                ("tile_columns", U32_ARG),
                ("token_rows", U32_ARG),
                ("tile_height", U32_ARG),
                ("tile_width", U32_ARG),
                ("CHANNELS", Value::from(channels)),
                ("PATCH_FRAMES", Value::Integer(1)),
                ("PATCH_SIDE", Value::Integer(1)),
                ("BLOCK", Value::from(BLOCK)),
                ("num_warps", Value::Integer(8)),
            ];
            let program = compute::module(TILE_STITCH_SOURCE, &constants)?;
            compute::launch(
                &program,
                Grid::new([width.div_ceil(BLOCK), height, channels * frames]),
                &mut [
                    Arg::Read(&tokens),
                    Arg::Read(&row_table),
                    Arg::Read(&col_table),
                    Arg::Write(&mut out),
                    Arg::Integer(frames),
                    Arg::Integer(width),
                    Arg::Integer(out_strides[0]),
                    Arg::Integer(out_strides[1]),
                    Arg::Integer(out_strides[2]),
                    Arg::Integer(tile_columns),
                    Arg::Integer(token_rows),
                    Arg::Integer(tile_h),
                    Arg::Integer(tile_w),
                ],
            )?;
        }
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
        if batch > 0 && out_len > 0 {
            launch_conv(
                a.x,
                a.weight,
                a.bias,
                &mut out,
                [k_len, 1, 1],
                [a.stride, 1, 1],
                [a.padding, 0, 0],
                [a.dilation, 1, 1],
                a.groups,
                false,
                false,
            )?;
        }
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
        if batch > 0 && out_len > 0 {
            launch_conv(
                a.x,
                a.weight,
                a.bias,
                &mut out,
                [k_len, 1, 1],
                [a.stride, 1, 1],
                [a.padding, 0, 0],
                [a.dilation, 1, 1],
                a.groups,
                true,
                false,
            )?;
        }
        *a.out = out;
        Ok(())
    }
}

struct BuiltinSnake;
impl Kernel<Snake> for BuiltinSnake {
    fn launch(&self, a: SnakeArgs<'_>) -> Result<()> {
        const BLOCK: usize = 1024;
        let shape = a.x.shape();
        if shape.len() != 3 {
            return Err(Error::new(format!(
                "snake expects 3D [batch, channels, width], got {shape:?}"
            )));
        }
        let (batch, channels, width) = (shape[0], shape[1], shape[2]);
        let mut out = Tensor::temporary(&shape, a.x.dtype());
        let count = numel(&shape);
        if count > 0 {
            let dtype = a.x.dtype();
            let constants: [Constant; 9] = [
                ("x_ptr", ptr_unaligned(dtype)),
                ("alpha_ptr", ptr_unaligned(a.alpha.dtype())),
                ("out_ptr", ptr_unaligned(out.dtype())),
                ("rows", I64_ARG),
                ("channels", I32_ARG),
                ("width", I32_ARG),
                ("BLOCK", Value::from(BLOCK)),
                ("PDL", Value::Bool(false)),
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
                    Arg::Integer(batch),
                    Arg::Integer(channels),
                    Arg::Integer(width),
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
        const BLOCK: usize = 1024;
        let shape = a.x.shape();
        if shape.len() != 3 {
            return Err(Error::new(format!(
                "adaptive_avg_pool expects 3D [rows, heads, width], got {shape:?}"
            )));
        }
        let (num_rows, heads, width) = (shape[0], shape[1], shape[2]);
        let output = a.columns;
        let mut out = Tensor::temporary(&[num_rows, output], a.x.dtype());
        if num_rows > 0 && heads > 0 && width > 0 && output > 0 {
            let window = width.div_ceil(output) + 1;
            let constants: [Constant; 13] = [
                ("x", ptr_unaligned(a.x.dtype())),
                ("out", ptr_unaligned(out.dtype())),
                ("rows", I64_ARG),
                ("heads", I32_ARG),
                ("width", I32_ARG),
                ("output", I32_ARG),
                ("HEADS", Value::from(heads)),
                ("WIDTH", Value::from(width)),
                ("OUTPUT", Value::from(output)),
                ("WINDOW", Value::from(window)),
                ("BLOCK", Value::from(BLOCK)),
                ("PDL", Value::Bool(false)),
                ("num_warps", Value::Integer(4)),
            ];
            let program = compute::module(ADAPTIVE_POOL_SOURCE, &constants)?;
            compute::launch(
                &program,
                Grid::linear((num_rows * output).div_ceil(BLOCK)),
                &mut [
                    Arg::Read(a.x),
                    Arg::Write(&mut out),
                    Arg::Integer(num_rows),
                    Arg::Integer(heads),
                    Arg::Integer(width),
                    Arg::Integer(output),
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
        const BLOCK: usize = 256;
        let shape = a.x.shape();
        let (batch, channels, length) = match *shape.as_slice() {
            [channels, length] => (None, channels, length),
            [batch, channels, length] => (Some(batch), channels, length),
            _ => {
                return Err(Error::new(format!(
                    "activation1d expects 2D [channels, length] or 3D [batch, channels, length], got {shape:?}"
                )));
            }
        };
        let taps = a.filter_up.width();
        let ratio = a.ratio;
        let padded = length * ratio + taps.saturating_sub(1);
        if taps == 0 || ratio == 0 || padded < taps {
            return Err(Error::new(format!(
                "activation1d invalid filter taps={taps}, ratio={ratio}, length={length}"
            )));
        }
        let out_length = (padded - taps) / ratio + 1;
        let out_shape = match batch {
            Some(b) => vec![b, channels, out_length],
            None => vec![channels, out_length],
        };
        let dtype = a.x.dtype();
        let mut out = Tensor::temporary(&out_shape, dtype);
        if channels > 0 && length > 0 && batch.unwrap_or(1) > 0 {
            let constants: [Constant; 16] = [
                ("values_ptr", ptr(dtype)),
                ("alpha_ptr", F32_PTR_UNALIGNED),
                ("beta_ptr", F32_PTR_UNALIGNED),
                ("filter_up_ptr", ptr(a.filter_up.dtype())),
                ("filter_down_ptr", ptr(a.filter_down.dtype())),
                ("out_ptr", ptr(out.dtype())),
                ("KERNEL", Value::from(taps)),
                ("RATIO", Value::from(ratio)),
                ("BLOCK", Value::from(BLOCK)),
                ("num_warps", Value::Integer(4)),
                ("channels", I32_ARG),
                ("kernel", I32_ARG),
                ("ratio", I32_ARG),
                ("length", I32_ARG),
                ("out_length", I32_ARG),
                ("block", I32_ARG),
            ];
            let program = compute::module(ACTIVATION1D_SOURCE, &constants)?;
            let grid = Grid::new([channels, length.div_ceil(BLOCK), 1]);
            match batch {
                None => {
                    compute::launch(
                        &program,
                        grid,
                        &mut [
                            Arg::Read(a.x),
                            Arg::Read(a.alpha),
                            Arg::Read(a.beta),
                            Arg::Read(a.filter_up),
                            Arg::Read(a.filter_down),
                            Arg::Write(&mut out),
                            Arg::Integer(channels),
                            Arg::Integer(taps),
                            Arg::Integer(ratio),
                            Arg::Integer(length),
                            Arg::Integer(out_length),
                            Arg::Integer(BLOCK),
                        ],
                    )?;
                }
                Some(b_count) => {
                    for b in 0..b_count {
                        let x_b = a.x.narrow(0, b, 1)?.reshape(&[channels, length])?;
                        let mut o_b = out.narrow(0, b, 1)?.reshape(&[channels, out_length])?;
                        compute::launch(
                            &program,
                            grid,
                            &mut [
                                Arg::Read(&x_b),
                                Arg::Read(a.alpha),
                                Arg::Read(a.beta),
                                Arg::Read(a.filter_up),
                                Arg::Read(a.filter_down),
                                Arg::Write(&mut o_b),
                                Arg::Integer(channels),
                                Arg::Integer(taps),
                                Arg::Integer(ratio),
                                Arg::Integer(length),
                                Arg::Integer(out_length),
                                Arg::Integer(BLOCK),
                            ],
                        )?;
                    }
                }
            }
        }
        *a.out = out;
        Ok(())
    }
}

struct BuiltinBlend;
impl Kernel<Blend> for BuiltinBlend {
    fn launch(&self, a: BlendArgs<'_>) -> Result<()> {
        const BLOCK: usize = 1024;
        let shape = a.current.shape();
        if shape.len() != 4 {
            return Err(Error::new(format!(
                "blend expects 4D [channels, frames, rows, columns], got {shape:?}"
            )));
        }
        if !matches!(a.axis, 1..=3) {
            return Err(Error::new(format!(
                "blend supports axis 1, 2, or 3, got {}",
                a.axis
            )));
        }
        let dtype = a.current.dtype();
        let mut out = Tensor::temporary(&shape, dtype);
        let count = numel(&shape);
        if count > 0 {
            // `_cross_fade_kernel` blends along axis 2 (`rows`) or axis 3 (`columns`) using
            // explicit outer strides. For axis 1 (`frames`), swap axes 1 and 2 in the logical
            // extents and strides with `AXIS = 2`, leaving the unit-strided last axis intact.
            let prev_s = a.previous.strides();
            let cur_s = a.current.strides();
            let out_s = out.strides();
            let (kernel_axis, frames, rows_dim, ps, cs, os) = if a.axis == 1 {
                (
                    2usize,
                    shape[2],
                    shape[1],
                    [prev_s[0], prev_s[2], prev_s[1]],
                    [cur_s[0], cur_s[2], cur_s[1]],
                    [out_s[0], out_s[2], out_s[1]],
                )
            } else {
                (
                    a.axis,
                    shape[1],
                    shape[2],
                    [prev_s[0], prev_s[1], prev_s[2]],
                    [cur_s[0], cur_s[1], cur_s[2]],
                    [out_s[0], out_s[1], out_s[2]],
                )
            };
            let constants: [Constant; 24] = [
                ("previous_ptr", ptr_unaligned(dtype)),
                ("current_ptr", ptr_unaligned(dtype)),
                ("out_ptr", ptr_unaligned(dtype)),
                ("extent", U32_ARG),
                ("axis", U32_ARG),
                ("channels", U32_ARG),
                ("frames", U32_ARG),
                ("rows", U32_ARG),
                ("columns", U32_ARG),
                ("previous_stride0", U32_ARG),
                ("previous_stride1", U32_ARG),
                ("previous_stride2", U32_ARG),
                ("current_stride0", U32_ARG),
                ("current_stride1", U32_ARG),
                ("current_stride2", U32_ARG),
                ("out_stride0", U32_ARG),
                ("out_stride1", U32_ARG),
                ("out_stride2", U32_ARG),
                ("block", U32_ARG),
                ("AXIS", Value::from(kernel_axis)),
                ("BLOCK", Value::from(BLOCK)),
                ("PDL", Value::Bool(false)),
                ("num_warps", Value::Integer(8)),
                ("enable_fp_fusion", Value::Bool(false)),
            ];
            let program = compute::module(CROSS_FADE_SOURCE, &constants)?;
            compute::launch(
                &program,
                Grid::linear(count.div_ceil(BLOCK)),
                &mut [
                    Arg::Read(a.previous),
                    Arg::Read(a.current),
                    Arg::Write(&mut out),
                    Arg::Integer(a.extent),
                    Arg::Integer(kernel_axis),
                    Arg::Integer(shape[0]),
                    Arg::Integer(frames),
                    Arg::Integer(rows_dim),
                    Arg::Integer(shape[3]),
                    Arg::Integer(ps[0]),
                    Arg::Integer(ps[1]),
                    Arg::Integer(ps[2]),
                    Arg::Integer(cs[0]),
                    Arg::Integer(cs[1]),
                    Arg::Integer(cs[2]),
                    Arg::Integer(os[0]),
                    Arg::Integer(os[1]),
                    Arg::Integer(os[2]),
                    Arg::Integer(BLOCK),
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
        let mut out =
            Tensor::temporary(&[x_shape[0], w_shape[0], out_t, out_h, out_w], a.x.dtype());
        if x_shape[0] > 0 && out_t > 0 && out_h > 0 && out_w > 0 {
            launch_conv(
                a.x,
                a.weight,
                a.bias,
                &mut out,
                [w_shape[2], w_shape[3], w_shape[4]],
                [st, sh, sw],
                [pt, ph, pw],
                [dt, dh, dw],
                a.groups,
                false,
                a.precision == precision::TF32,
            )?;
        }
        *a.out = out;
        Ok(())
    }
}

struct BuiltinCausalPad;
impl Kernel<CausalPad> for BuiltinCausalPad {
    fn launch(&self, a: CausalPadArgs<'_>) -> Result<()> {
        const ROW_PIXELS: usize = 512;
        const ROW_ELEMENTS: usize = 2048;
        const PAD_PIXELS: usize = 32;
        const PAD_CHANNELS: usize = 64;

        let in_shape = a.x.shape();
        if in_shape.len() != 5 {
            return Err(Error::new(format!(
                "causal_pad expects 5D input, got {in_shape:?}"
            )));
        }
        let (top, bottom, left, right) = parse_spatial_padding(a.spatial)?;
        let (batch, channels, in_frames, height, width) = (
            in_shape[0],
            in_shape[1],
            in_shape[2],
            in_shape[3],
            in_shape[4],
        );
        let out_frames = in_frames + a.front;
        let out_height = height + top + bottom;
        let out_width = width + left + right;
        let out_shape = [batch, channels, out_frames, out_height, out_width];
        let mut out = Tensor::temporary(&out_shape, a.x.dtype());
        if numel(&out_shape) > 0 {
            let in_s = a.x.strides();
            let out_s = out.strides();
            let row_major = out_s == crate::triton::contiguous_strides(&out_shape);
            let (block_pixels, block_channels) = if in_s[4] == 1 && row_major {
                let pixels = ROW_PIXELS.min(out_width.next_power_of_two().max(1));
                (pixels, ROW_ELEMENTS / pixels)
            } else {
                (PAD_PIXELS, PAD_CHANNELS)
            };
            let reflect = a.padding == padding::REFLECT;
            let dtype = a.x.dtype();
            let constants: [Constant; 25] = [
                ("values", ptr_unaligned(dtype)),
                ("out", ptr_unaligned(dtype)),
                ("stride_batch", I32_ARG),
                ("stride_channel", I32_ARG),
                ("stride_frame", I32_ARG),
                ("stride_height", I32_ARG),
                ("stride_width", I32_ARG),
                ("out_batch", I32_ARG),
                ("out_channel", I32_ARG),
                ("out_frame_stride", I32_ARG),
                ("out_height_stride", I32_ARG),
                ("out_width_stride", I32_ARG),
                ("height", I32_ARG),
                ("width", I32_ARG),
                ("out_frames", I32_ARG),
                ("out_height", I32_ARG),
                ("out_width", I32_ARG),
                ("channels", I32_ARG),
                ("pad_top", I32_ARG),
                ("pad_left", I32_ARG),
                ("pad_front", I32_ARG),
                ("reflect", Value::Bool(reflect)),
                ("block_pixels", Value::from(block_pixels)),
                ("block_channels", Value::from(block_channels)),
                ("num_warps", Value::Integer(4)),
            ];
            let program = compute::module(FRAME_PAD_SOURCE, &constants)?;
            compute::launch(
                &program,
                Grid::new([
                    batch * out_frames * out_height,
                    out_width.div_ceil(block_pixels),
                    channels.div_ceil(block_channels),
                ]),
                &mut [
                    Arg::Read(a.x),
                    Arg::Write(&mut out),
                    Arg::Integer(in_s[0]),
                    Arg::Integer(in_s[1]),
                    Arg::Integer(in_s[2]),
                    Arg::Integer(in_s[3]),
                    Arg::Integer(in_s[4]),
                    Arg::Integer(out_s[0]),
                    Arg::Integer(out_s[1]),
                    Arg::Integer(out_s[2]),
                    Arg::Integer(out_s[3]),
                    Arg::Integer(out_s[4]),
                    Arg::Integer(height),
                    Arg::Integer(width),
                    Arg::Integer(out_frames),
                    Arg::Integer(out_height),
                    Arg::Integer(out_width),
                    Arg::Integer(channels),
                    Arg::Integer(top),
                    Arg::Integer(left),
                    Arg::Integer(a.front),
                ],
            )?;
        }
        *a.out = out;
        Ok(())
    }
}

struct BuiltinFrameNormPad;
impl Kernel<FrameNormPad> for BuiltinFrameNormPad {
    fn launch(&self, a: FrameNormPadArgs<'_>) -> Result<()> {
        let in_shape = a.x.shape();
        if in_shape.len() != 5 {
            return Err(Error::new(format!(
                "frame_norm_pad expects 5D input, got {in_shape:?}"
            )));
        }
        let (top, bottom, left, right) = parse_spatial_padding(a.spatial)?;
        let (batch, channels, frames, height, width) = (
            in_shape[0],
            in_shape[1],
            in_shape[2],
            in_shape[3],
            in_shape[4],
        );
        if a.groups == 0 || !channels.is_multiple_of(a.groups) {
            return Err(Error::new(format!(
                "frame_norm_pad: {channels} channels do not divide into {} groups",
                a.groups
            )));
        }
        let out_frames = frames + a.front;
        let out_rows = height + top + bottom;
        let out_columns = width + left + right;
        let out_shape = [batch, channels, out_frames, out_rows, out_columns];
        let out = Tensor::temporary(&out_shape, a.x.dtype());
        if batch > 0 && frames > 0 && channels > 0 {
            let in_s = a.x.strides();
            let out_s = out.strides();
            let pixel_stride = if in_s[4] == 1 && in_s[3] == width && in_s[2] == height * width {
                1usize
            } else if in_s[1] == 1
                && in_s[4] == channels
                && in_s[3] == width * channels
                && in_s[2] == height * width * channels
            {
                channels
            } else {
                return Err(Error::new(format!(
                    "frame_norm_pad expects channel-first or channels-last input, got strides {in_s:?}"
                )));
            };
            let pixels = height * width;
            let channels_per_group = channels / a.groups;
            let has_affine = a.weight.handle() != 0 && a.bias.handle() != 0;
            // `Normalization`: 0 = Fused, 1 = Centered, 2 = SinglePixel (`crates/kernels/src/frame/mod.rs`).
            let normalization = if pixels == 1 {
                2usize
            } else if has_affine {
                0usize
            } else {
                1usize
            };
            let reflect = usize::from(a.padding == padding::REFLECT);

            let mean = Tensor::temporary(&[batch * frames, a.groups], DType::F32);
            let rstd = Tensor::temporary(&[batch * frames, a.groups], DType::F32);
            let moments_prog = compute::module(FRAME_MOMENTS_SOURCE, &[])?;
            let norm_pad_prog = compute::module(FRAME_NORM_PAD_SOURCE, &[])?;

            for sample in 0..batch {
                let x_s = a.x.narrow(0, sample, 1)?;
                let mut mean_s = mean.narrow(0, sample * frames, frames)?;
                let mut rstd_s = rstd.narrow(0, sample * frames, frames)?;
                compute::launch(
                    &moments_prog,
                    Grid::linear(1),
                    &mut [
                        Arg::Read(&x_s),
                        Arg::Integer(in_s[0]),
                        Arg::Integer(in_s[1]),
                        Arg::Integer(in_s[2]),
                        Arg::Integer(pixel_stride),
                        Arg::Integer(frames),
                        Arg::Integer(pixels),
                        Arg::Integer(channels_per_group),
                        Arg::Integer(a.groups),
                        Arg::Float(a.eps),
                        Arg::Write(&mut mean_s),
                        Arg::Write(&mut rstd_s),
                    ],
                )?;

                let mut out_s_view = out.narrow(0, sample, 1)?;
                let mut norm_args = vec![
                    Arg::Read(&x_s),
                    Arg::Integer(in_s[0]),
                    Arg::Integer(in_s[1]),
                    Arg::Integer(in_s[2]),
                    Arg::Read(&mean_s),
                    Arg::Read(&rstd_s),
                ];
                if has_affine {
                    norm_args.push(Arg::Read(a.weight));
                    norm_args.push(Arg::Read(a.bias));
                } else {
                    norm_args.push(Arg::Integer(0));
                    norm_args.push(Arg::Integer(0));
                }
                norm_args.extend([
                    Arg::Write(&mut out_s_view),
                    Arg::Integer(out_s[0]),
                    Arg::Integer(out_s[1]),
                    Arg::Integer(out_s[2]),
                    Arg::Integer(out_s[3]),
                    Arg::Integer(out_s[4]),
                    Arg::Integer(channels),
                    Arg::Integer(frames),
                    Arg::Integer(height),
                    Arg::Integer(width),
                    Arg::Integer(out_frames),
                    Arg::Integer(out_rows),
                    Arg::Integer(out_columns),
                    Arg::Integer(channels_per_group),
                    Arg::Integer(a.groups),
                    Arg::Integer(top),
                    Arg::Integer(left),
                    Arg::Integer(a.front),
                    Arg::Integer(reflect),
                    Arg::Integer(normalization),
                ]);
                compute::launch(&norm_pad_prog, Grid::linear(1), &mut norm_args)?;
            }
        }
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
            // Reassemble the full 64-bit Philox key into a 1-element device `I64` table and
            // launch with `ROWS = true` so the upper 32 bits are never truncated on `wasm32`.
            let key_bits: u64 = ((a.seed_high as u64) << 32) | ((a.seed_low as u64) & 0xffff_ffff);
            let keys_host = Tensor::host(&[key_bits as i64], &[1])?;
            let keys_dev = Tensor::temporary(&[1], DType::I64);
            base::copy(keys_dev.handle(), keys_host.handle())?;

            let constants: [Constant; 11] = [
                ("out_ptr", ptr_unaligned(out.dtype())),
                ("keys_ptr", I64_PTR_UNALIGNED),
                ("elements", I64_ARG),
                ("stage", I32_ARG),
                ("draw", I32_ARG),
                ("key", I64_ARG),
                ("offset", I64_ARG),
                ("BLOCK", Value::from(BLOCK)),
                ("NORMAL", Value::Bool(true)),
                ("ROWS", Value::Bool(true)),
                ("num_warps", Value::Integer(4)),
            ];
            let program = compute::module(PHILOX_NOISE_SOURCE, &constants)?;
            compute::launch(
                &program,
                Grid::new([1, count.div_ceil(BLOCK), 1]),
                &mut [
                    Arg::Write(&mut out),
                    Arg::Read(&keys_dev),
                    Arg::Integer(count),
                    Arg::Integer(0),
                    Arg::Integer(0),
                    Arg::Integer(0),
                    Arg::Integer(a.offset),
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
        const APPLY_TOKENS: usize = 8;
        const APPLY_HEADS: usize = 128;

        let shape = a.x.shape();
        if shape.len() != 3 {
            return Err(Error::new(format!(
                "apply_rotary_emb expects 3D [tokens, heads, head_dim], got {shape:?}"
            )));
        }
        let (tokens, heads, head_dim) = (shape[0], shape[1], shape[2]);
        let mut out = Tensor::temporary(&shape, a.x.dtype());
        if tokens > 0 && heads > 0 && head_dim > 0 {
            let pairs = a.cos.width();
            let rotated = 2 * pairs;
            if rotated == 0 || rotated > head_dim {
                return Err(Error::new(format!(
                    "apply_rotary_emb: rotated width {rotated} does not fit head_dim {head_dim}"
                )));
            }
            if heads > APPLY_HEADS {
                return Err(Error::new(format!(
                    "apply_rotary_emb: {heads} heads exceed tile of {APPLY_HEADS}"
                )));
            }
            let narrowed = rotated != head_dim;
            let mut constants: Vec<Constant> = vec![
                ("x", ptr_unaligned(a.x.dtype())),
                ("cosine", F32_PTR_UNALIGNED),
                ("sine", F32_PTR_UNALIGNED),
                ("out", ptr_unaligned(out.dtype())),
                ("tokens", U64_ARG),
            ];
            if narrowed {
                constants.push(("rotated", U32_ARG));
            }
            constants.extend([
                ("ROTATED", Value::from(rotated)),
                ("PAIRS", Value::from(pairs)),
                ("PAIRS_TILE", Value::from(pairs.next_power_of_two())),
                ("HEAD_DIM", Value::from(head_dim)),
                ("HEADS", Value::from(heads)),
                ("ROWS", Value::from(APPLY_TOKENS)),
                ("HEADS_TILE", Value::from(APPLY_HEADS)),
                ("INTERLEAVED", Value::Bool(false)),
                ("PDL", Value::Bool(false)),
                ("num_warps", Value::Integer(4)),
            ]);
            let source = if narrowed {
                ROPE_APPLY_NARROWED_SOURCE
            } else {
                ROPE_APPLY_FULL_SOURCE
            };
            let program = compute::module(source, &constants)?;
            let mut arguments = vec![
                Arg::Read(a.x),
                Arg::Read(a.cos),
                Arg::Read(a.sin),
                Arg::Write(&mut out),
                Arg::Integer(tokens),
            ];
            if narrowed {
                arguments.push(Arg::Integer(rotated));
            }
            compute::launch(
                &program,
                Grid::linear(tokens.div_ceil(APPLY_TOKENS)),
                &mut arguments,
            )?;
        }
        *a.out = out;
        Ok(())
    }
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
