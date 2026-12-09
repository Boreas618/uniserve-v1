//! Rotary positional embedding frequencies (`inv_freq`), factor computation (`rotary`), and
//! fused in-place per-head Q/K RMSNorm + RoPE (`qk_norm_rope`).

use hlse::compute::{Arg, Constant, File, Grid, Source, Value};
use hlse::kernel::Kernel;
use hlse::tensor::{DType, Tensor};
use hlse::{Error, Result, base, compute, register};
use layers::ops::{InvFreq, InvFreqArgs, QkNormRope, QkNormRopeArgs, Rotary, RotaryArgs};

use crate::triton::{
    F32_ARG, I64_ARG, ROTARY_FACTORS_SOURCE, U32_ARG, U64_ARG, capability_at_least, ptr_unaligned,
    row_major,
};

const QK_NORM_ROPE_FILES: &[File] = &[hlse::kernel_file!(
    "qk_norm_rope.py",
    "sequence/rope/qk_norm_rope.py"
)];

const QK_NORM_ROPE_SOURCE: Source = Source::Triton {
    files: QK_NORM_ROPE_FILES,
    module: "qk_norm_rope",
    kernel: "_qk_norm_rope_inplace_kernel",
};

const QK_NORM_ROPE_NARROWED_SOURCE: Source = Source::Triton {
    files: QK_NORM_ROPE_FILES,
    module: "qk_norm_rope",
    kernel: "_qk_norm_rope_narrowed_inplace_kernel",
};

/// `qk_norm_rope` of a call without rotary factors (NoPE): the weighted norm alone, a program
/// with no factor ports.
const QK_NORM_SOURCE: Source = Source::Triton {
    files: QK_NORM_ROPE_FILES,
    module: "qk_norm_rope",
    kernel: "_qk_norm_inplace_kernel",
};

const ROTARY_CUDA_SOURCE: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("rotary_build.py", "sequence/rope/rotary_build.py"),
        hlse::kernel_file!("rotary_cuda.cu", "sequence/rope/rotary_cuda.cu"),
    ],
    module: "rotary_build",
};

/// Computes inverse RoPE frequencies `1 / theta^(2*i / axis_dim)` repeated over `axes`
/// (`[axes * (dim / axes / 2)]` FP32 on device).
fn rope_inv_freq(dim: usize, theta: f32, axes: usize) -> Result<Tensor> {
    let axes = axes.max(1);
    let axis_dim = dim / axes;
    let pairs_per_axis = axis_dim / 2;
    let mut values = Vec::with_capacity(pairs_per_axis * axes);
    let theta = f64::from(theta);
    let denom = axis_dim as f64;
    for _ in 0..axes {
        for i in 0..pairs_per_axis {
            let exp = (2 * i) as f64 / denom;
            values.push((1.0 / theta.powf(exp)) as f32);
        }
    }
    let host = Tensor::host(&values, &[values.len()])?;
    let device = Tensor::new(&[values.len()], DType::F32);
    base::copy(device.handle(), host.handle())?;
    Ok(device)
}

struct BuiltinInvFreq;
impl Kernel<InvFreq> for BuiltinInvFreq {
    fn launch(&self, a: InvFreqArgs<'_>) -> Result<()> {
        *a.out = rope_inv_freq(a.dim, a.theta, a.axes.max(1))?;
        Ok(())
    }
}

struct BuiltinRotary;
impl Kernel<Rotary> for BuiltinRotary {
    fn launch(&self, a: RotaryArgs<'_>) -> Result<()> {
        const BLOCK: usize = 256;
        let tokens = a.positions.len();
        let pairs = a.inv_freq.len();
        let total = tokens * pairs;
        if total == 0 {
            return Ok(());
        }
        let cuda_kernel = match a.positions.dtype() {
            DType::I32 => Some("hlse_rotary_1d_f32_i32"),
            DType::I64 => Some("hlse_rotary_1d_f32_i64"),
            DType::U32 => Some("hlse_rotary_1d_f32_u32"),
            _ => None,
        };
        if let Some(kernel) = cuda_kernel
            && a.inv_freq.dtype() == DType::F32
            && a.cos.dtype() == DType::F32
            && a.sin.dtype() == DType::F32
            && row_major(&a.positions.shape(), &a.positions.strides())
            && row_major(&a.inv_freq.shape(), &a.inv_freq.strides())
            && row_major(&a.cos.shape(), &a.cos.strides())
            && row_major(&a.sin.shape(), &a.sin.strides())
            && capability_at_least(9, 0)
        {
            let program = compute::module(ROTARY_CUDA_SOURCE, &[("KERNEL", Value::Text(kernel))])?;
            return compute::launch(
                &program,
                Grid::linear(total.div_ceil(128)),
                &mut [
                    Arg::Read(a.positions),
                    Arg::Read(a.inv_freq),
                    Arg::Write(a.cos),
                    Arg::Write(a.sin),
                    Arg::from(total as i64),
                    Arg::from(pairs as i32),
                    Arg::from(1.0_f32),
                ],
            );
        }
        let constants: [Constant; 14] = [
            ("positions", ptr_unaligned(a.positions.dtype())),
            ("frequencies", ptr_unaligned(a.inv_freq.dtype())),
            ("cosine", ptr_unaligned(a.cos.dtype())),
            ("sine", ptr_unaligned(a.sin.dtype())),
            ("total", U64_ARG),
            ("columns", U32_ARG),
            ("scale", F32_ARG),
            ("AXES", Value::Integer(1)),
            ("HALVES", Value::List(vec![0])),
            ("CUTS", Value::List(vec![0])),
            ("INTERLEAVED", Value::Bool(false)),
            ("BLOCK", Value::from(BLOCK)),
            ("PDL", Value::Bool(true)),
            ("num_warps", Value::Integer(4)),
        ];
        let program = compute::module(ROTARY_FACTORS_SOURCE, &constants)?;
        compute::launch(
            &program,
            Grid::linear(total.div_ceil(BLOCK)),
            &mut [
                Arg::Read(a.positions),
                Arg::Read(a.inv_freq),
                Arg::Write(a.cos),
                Arg::Write(a.sin),
                Arg::from(total),
                Arg::from(pairs),
                Arg::from(1.0),
            ],
        )
    }
}

/// In-place per-head Q/K RMS normalization and RoPE launcher (`qk_norm_rope.py`).
///
/// Serves both weighted (`weights = Some((q_weight, k_weight))`) and unweighted
/// (`weights = None`) invocations of [`BuiltinQkNormRope`] as well as fused attention kernels.
pub(crate) fn launch_qk_norm_rope(
    operator: &str,
    (query, key): (Option<&mut Tensor>, &mut Tensor),
    weights: Option<(&Tensor, &Tensor)>,
    (cos, sin): (&Tensor, &Tensor),
    eps: f32,
    (centred, interleaved, pdl): (bool, bool, bool),
) -> Result<()> {
    const QK_NORM_ROWS: usize = 16;
    let k_shape = key.shape();
    if k_shape.len() != 3 {
        return Err(Error::new(format!(
            "{operator} expects 3D [tokens, heads, head_dim] key, got {k_shape:?}"
        )));
    }
    let (tokens, k_heads, head_dim) = (k_shape[0], k_shape[1], k_shape[2]);
    let k_strides = key.strides();
    if k_strides[2] != 1 || (k_heads > 1 && k_strides[1] != head_dim) {
        return Err(Error::new(format!(
            "{operator}: key must be contiguous within each token's heads, got strides {k_strides:?}"
        )));
    }
    let k_token_stride = k_strides[0];
    let k_dtype = key.dtype();
    let affine = weights.is_some();
    let k_weight_dtype = match weights {
        Some((_, kw)) => {
            if !kw.is_bound() {
                return Err(Error::new(format!("{operator}: key_weight must be bound")));
            }
            kw.dtype()
        }
        None => k_dtype,
    };

    let (q_heads, q_token_stride, q_dtype, q_weight_dtype) = match query.as_deref() {
        Some(q) => {
            let q_shape = q.shape();
            if q_shape.len() != 3 || q_shape[0] != tokens || q_shape[2] != head_dim {
                return Err(Error::new(format!(
                    "{operator} expects 3D [{tokens}, q_heads, {head_dim}] query, got {q_shape:?}"
                )));
            }
            let q_heads = q_shape[1];
            let q_strides = q.strides();
            if q_strides[2] != 1 || (q_heads > 1 && q_strides[1] != head_dim) {
                return Err(Error::new(format!(
                    "{operator}: query must be contiguous within each token's heads, got strides {q_strides:?}"
                )));
            }
            let qw_dtype = match weights {
                Some((qw, _)) => {
                    if !qw.is_bound() {
                        return Err(Error::new(format!(
                            "{operator}: query_weight must be bound when query is present"
                        )));
                    }
                    qw.dtype()
                }
                None => q.dtype(),
            };
            (q_heads, q_strides[0], q.dtype(), qw_dtype)
        }
        None => (0, 0, k_dtype, k_weight_dtype),
    };
    if cos.is_bound() != sin.is_bound() {
        return Err(Error::new(format!(
            "{operator}: the cosine and sine factors are bound together or not at all"
        )));
    }
    if tokens == 0 {
        return Ok(());
    }
    let programs =
        (tokens * q_heads).div_ceil(QK_NORM_ROWS) + (tokens * k_heads).div_ceil(QK_NORM_ROWS);
    let has_query = query.is_some();

    // A call without factors (NoPE) normalizes and turns nothing: its own program, which
    // has no factor ports.
    if !cos.is_bound() {
        let Some((q_weight, k_weight)) = weights else {
            return Err(Error::new(format!(
                "{operator}: unweighted NoPE normalization is not supported"
            )));
        };
        let constants: [Constant; 15] = [
            ("query_ptr", ptr_unaligned(q_dtype)),
            ("key_ptr", ptr_unaligned(k_dtype)),
            ("q_weight_ptr", ptr_unaligned(q_weight_dtype)),
            ("k_weight_ptr", ptr_unaligned(k_weight_dtype)),
            ("tokens", I64_ARG),
            ("q_token_stride", I64_ARG),
            ("k_token_stride", I64_ARG),
            ("epsilon", F32_ARG),
            ("Q_HEADS", Value::from(q_heads)),
            ("K_HEADS", Value::from(k_heads)),
            ("DIM", Value::from(head_dim)),
            ("ROWS", Value::from(QK_NORM_ROWS)),
            ("CENTRED", Value::Bool(centred)),
            ("PDL", Value::Bool(pdl)),
            ("num_warps", Value::Integer(4)),
        ];
        let program = compute::module(QK_NORM_SOURCE, &constants)?;
        return compute::launch(
            &program,
            Grid::linear(programs),
            &mut [
                match query {
                    Some(q) => Arg::Write(q),
                    None => Arg::from(0),
                },
                Arg::Write(key),
                if has_query {
                    Arg::Read(q_weight)
                } else {
                    Arg::from(0)
                },
                Arg::Read(k_weight),
                Arg::from(tokens),
                Arg::from(q_token_stride),
                Arg::from(k_token_stride),
                Arg::from(eps),
            ],
        );
    }

    let pairs = cos.width();
    let rotated = 2 * pairs;
    if rotated == 0 || rotated > head_dim {
        return Err(Error::new(format!(
            "{operator}: rotated width {rotated} does not fit head_dim {head_dim}"
        )));
    }
    let narrowed = rotated != head_dim;

    let mut constants: Vec<Constant> = vec![
        ("query_ptr", ptr_unaligned(q_dtype)),
        ("key_ptr", ptr_unaligned(k_dtype)),
        ("q_weight_ptr", ptr_unaligned(q_weight_dtype)),
        ("k_weight_ptr", ptr_unaligned(k_weight_dtype)),
        ("cosine_ptr", ptr_unaligned(cos.dtype())),
        ("sine_ptr", ptr_unaligned(sin.dtype())),
        ("tokens", I64_ARG),
        ("q_token_stride", I64_ARG),
        ("k_token_stride", I64_ARG),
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
        ("INTERLEAVED", Value::Bool(interleaved)),
        ("AFFINE", Value::Bool(affine)),
        ("CENTRED", Value::Bool(centred)),
        ("PDL", Value::Bool(pdl)),
        ("num_warps", Value::Integer(4)),
    ]);
    let source = if narrowed {
        QK_NORM_ROPE_NARROWED_SOURCE
    } else {
        QK_NORM_ROPE_SOURCE
    };
    let program = compute::module(source, &constants)?;
    let (qw_arg, kw_arg) = match weights {
        Some((qw, kw)) => (
            if has_query {
                Arg::Read(qw)
            } else {
                Arg::from(0)
            },
            Arg::Read(kw),
        ),
        None => (Arg::from(0), Arg::from(0)),
    };
    let mut arguments = vec![
        match query {
            Some(q) => Arg::Write(q),
            None => Arg::from(0),
        },
        Arg::Write(key),
        qw_arg,
        kw_arg,
        Arg::Read(cos),
        Arg::Read(sin),
        Arg::from(tokens),
        Arg::from(q_token_stride),
        Arg::from(k_token_stride),
        Arg::from(eps),
    ];
    if narrowed {
        arguments.push(Arg::from(rotated));
    }
    compute::launch(&program, Grid::linear(programs), &mut arguments)
}

struct BuiltinQkNormRope;
impl Kernel<QkNormRope> for BuiltinQkNormRope {
    fn launch(&self, a: QkNormRopeArgs<'_>) -> Result<()> {
        let weights = if a.key_weight.is_bound() {
            Some((a.query_weight, a.key_weight))
        } else if a.query_weight.is_bound() {
            return Err(Error::new(
                "qk_norm_rope: query_weight cannot be bound without key_weight",
            ));
        } else {
            None
        };
        let pdl = weights.is_some();
        launch_qk_norm_rope(
            "qk_norm_rope",
            (a.query, a.key),
            weights,
            (a.cos, a.sin),
            a.eps,
            (a.centred, a.interleaved, pdl),
        )
    }
}

pub(super) fn register() {
    register::kernel::<InvFreq>("", BuiltinInvFreq);
    register::kernel::<Rotary>("", BuiltinRotary);
    register::kernel::<QkNormRope>("", BuiltinQkNormRope);
}
