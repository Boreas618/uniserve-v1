//! Functional operators: projections, norms, dense/sparse attention, rotary factors,
//! convolutions, video/audio processing, noise, and diffusion solver steps.

mod attention;
mod media;

use evoserve::compute::{Arg, Constant, File, Grid, Source, Value};
use evoserve::kernel::Kernel;
use evoserve::tensor::{DType, Tensor};
use evoserve::{Error, Result, base, compute, register};
use layers::ops::{
    AddNoise, AddNoiseArgs, ApplyRotaryEmb, ApplyRotaryEmbArgs, EulerStep, EulerStepArgs,
    GatedResidual, GatedResidualArgs, LayerNorm, LayerNormArgs, Linear, LinearArgs,
    ModulatedRmsNorm, ModulatedRmsNormArgs, ModulatedRmsNormResidual, ModulatedRmsNormResidualArgs,
    QkRmsRope, QkRmsRopeArgs, RmsNormAs, RmsNormAsArgs, RopeFrequencies, RopeFrequenciesArgs,
    RotaryFactors, RotaryFactorsArgs, ScaleNoise, ScaleNoiseArgs, ScaledResidualLayerNorm,
    ScaledResidualLayerNormArgs, ScaledResidualRmsNorm, ScaledResidualRmsNormArgs, Sinusoidal,
    SinusoidalArgs, ValueFirstSwiglu, ValueFirstSwigluArgs,
};

use crate::triton::{
    EULER_STEP_SOURCE, F32_ARG, F32_PTR_UNALIGNED, I32_ARG, I64_ARG,
    ROTARY_FACTORS_SECTIONED_SOURCE, ROTARY_FACTORS_SOURCE, U32_ARG, U64_ARG, cols, copy, dtype_of,
    extent, launch_gemm, launch_scaled_add, numel, parse_extents, ptr, ptr_unaligned, row_stride,
    row_tile, row_warps, rows,
};

const RMS_NORM_SOURCE: Source = Source::Triton {
    files: &[evoserve::kernel_file!(
        "rms_norm.py",
        "element/norm/rms_norm.py"
    )],
    module: "rms_norm",
    kernel: "_rms_norm_kernel",
};

const LAYER_NORM_SOURCE: Source = Source::Triton {
    files: &[evoserve::kernel_file!(
        "layer_norm.py",
        "element/norm/layer_norm.py"
    )],
    module: "layer_norm",
    kernel: "_layer_norm_kernel",
};

const GATED_RESIDUAL_SOURCE: Source = Source::Triton {
    files: &[evoserve::kernel_file!(
        "gated_residual.py",
        "element/modulation/gated_residual.py"
    )],
    module: "gated_residual",
    kernel: "_gated_residual_kernel",
};

const MODULATED_RMS_NORM_SOURCE: Source = Source::Triton {
    files: &[evoserve::kernel_file!(
        "modulated_rms_norm.py",
        "element/modulation/modulated_rms_norm.py"
    )],
    module: "modulated_rms_norm",
    kernel: "_modulated_rms_kernel",
};

const SCALED_RESIDUAL_RMS_SOURCE: Source = Source::Triton {
    files: &[evoserve::kernel_file!(
        "scaled_residual_rms_norm.py",
        "element/residual/scaled_residual_rms_norm.py"
    )],
    module: "scaled_residual_rms_norm",
    kernel: "_scaled_residual_rms_norm_kernel",
};

const SCALED_RESIDUAL_LN_SOURCE: Source = Source::Triton {
    files: &[evoserve::kernel_file!(
        "scaled_residual_layer_norm.py",
        "element/residual/scaled_residual_layer_norm.py"
    )],
    module: "scaled_residual_layer_norm",
    kernel: "_scaled_residual_layer_norm_kernel",
};

const VALUE_FIRST_SWIGLU_SOURCE: Source = Source::Triton {
    files: &[evoserve::kernel_file!(
        "value_first_swiglu.py",
        "element/activation/value_first_swiglu.py"
    )],
    module: "value_first_swiglu",
    kernel: "_value_first_swiglu_kernel",
};

const ROPE_APPLY_FILES: &[File] = &[evoserve::kernel_file!(
    "rope_apply.py",
    "sequence/rope/rope_apply.py"
)];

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

const QK_NORM_ROPE_UNWEIGHTED_FILES: &[File] = &[evoserve::kernel_file!(
    "qk_norm_rope.py",
    "sequence/rope/qk_norm_rope.py"
)];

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

struct BuiltinLinear;
impl Kernel<Linear> for BuiltinLinear {
    fn launch(&self, a: LinearArgs<'_>) -> Result<()> {
        let mut out_shape = a.x.shape();
        if let Some(last) = out_shape.last_mut() {
            *last = a.weight.len();
        }
        let mut out = Tensor::temporary(&out_shape, a.x.dtype());
        let bias = (a.bias.handle() != 0).then_some(a.bias);
        launch_gemm(a.x, a.weight, bias, None, &mut out, false, 1.0)?;
        *a.out = out;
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
                    Arg::from(columns),
                    Arg::from(a.eps),
                    Arg::from(usize::from(has_bias)),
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
                    // No FP8 output: the kernel stores no row scale, so its pointer is null.
                    Arg::from(0),
                    Arg::Read(a.x),
                    Arg::from(0),
                    Arg::from(shift_stride),
                    Arg::from(scale_stride),
                ],
            )?;
        }
        *a.out = out;
        Ok(())
    }
}

struct BuiltinGatedResidual;
impl Kernel<GatedResidual> for BuiltinGatedResidual {
    fn launch(&self, a: GatedResidualArgs<'_>) -> Result<()> {
        // The columns one program writes of a row.
        const BLOCK: usize = 2048;
        let shape = a.residual.shape();
        let num_rows = rows(&shape);
        let columns = cols(&shape);
        let dtype = a.residual.dtype();
        if a.update.shape() != shape || a.update.dtype() != dtype || a.rows.len() != num_rows {
            return Err(Error::new(format!(
                "gated_residual reads a residual and an update of one shape and type and one \
                 modulation row per row, got {shape:?} {dtype:?}, {:?} {:?} and {} rows",
                a.update.shape(),
                a.update.dtype(),
                a.rows.len()
            )));
        }
        // The kernel addresses the activation rows `columns` apart, and each row's gate in place.
        let packed = |tensor: &Tensor| {
            tensor.strides().last().is_none_or(|stride| *stride == 1)
                && (num_rows <= 1 || row_stride(tensor) == columns)
        };
        let gate_columns = a.gate.strides().last().is_none_or(|stride| *stride == 1);
        if !packed(a.residual) || !packed(a.update) || !gate_columns || a.gate.width() < columns {
            return Err(Error::new(
                "gated_residual reads contiguous rows of the residual and the update, and gate \
                 rows of contiguous columns",
            ));
        }
        let mut out = Tensor::temporary(&shape, dtype);
        if num_rows > 0 && columns > 0 {
            let gate_stride = row_stride(a.gate);
            // No fused multiply-add: the product rounds to the rows' type before the sum.
            let constants: [Constant; 10] = [
                ("residual_ptr", ptr(dtype)),
                ("update_ptr", ptr(dtype)),
                ("gate_ptr", ptr(a.gate.dtype())),
                ("row_indices_ptr", ptr(a.rows.dtype())),
                ("out_ptr", ptr(dtype)),
                ("gate_row_stride", extent(gate_stride)),
                ("WIDTH", Value::from(columns)),
                ("BLOCK", Value::from(BLOCK)),
                ("num_warps", Value::Integer(8)),
                ("enable_fp_fusion", Value::Bool(false)),
            ];
            let program = compute::module(GATED_RESIDUAL_SOURCE, &constants)?;
            compute::launch(
                &program,
                Grid::new([num_rows, columns.div_ceil(BLOCK), 1]),
                &mut [
                    Arg::Read(a.residual),
                    Arg::Read(a.update),
                    Arg::Read(a.gate),
                    Arg::Read(a.rows),
                    Arg::Write(&mut out),
                    Arg::from(gate_stride),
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
            copy(a.update, &mut residual)?;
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
                    // No FP8 output: the kernel stores no row scale, so its pointer is null.
                    Arg::from(0),
                    Arg::Read(a.hidden),
                    Arg::from(gate_stride),
                    Arg::from(shift_stride),
                    Arg::from(scale_stride),
                ],
            )?;
        }
        *a.residual = residual;
        *a.normalized = normalized;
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
        // The rotation's axes, each its width of the rotated channels: none for one axis, and at
        // most the four the sectioned program indexes.
        let sections = parse_extents(a.sections)?;
        if sections.len() > 4 {
            return Err(Error::new(format!(
                "rotary_factors rotates at most four axes, not the sections {sections:?}"
            )));
        }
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
                Arg::from(total),
                Arg::from(pairs),
                Arg::from(1.0),
            ];
            if sectioned {
                arguments.push(Arg::from(axes));
                for w in widths {
                    arguments.push(Arg::from(w));
                }
            }
            compute::launch(
                &program,
                Grid::linear(total.div_ceil(BLOCK)),
                &mut arguments,
            )?;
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
/// Refuses operands `euler_step`'s program cannot read as it reads them: it indexes the sample,
/// the velocity and the levels as flat row-major arrays, so each must be contiguous, the sample
/// and the velocity of one shape, and the levels the `[2]` FP32 `(sigma, sigma_next)`. Each
/// operand is its `(shape, strides)`, the levels with their element type.
fn euler_operands(
    (sample, sample_strides): (&[usize], &[usize]),
    (velocity, velocity_strides): (&[usize], &[usize]),
    (levels, levels_strides, levels_dtype): (&[usize], &[usize], DType),
) -> Result<()> {
    if velocity != sample || levels != [2] || levels_dtype != DType::F32 {
        return Err(Error::new(format!(
            "euler_step reads a sample and a velocity of one shape and [2] F32 levels, got \
             {sample:?}, {velocity:?} and {levels:?} {levels_dtype:?}"
        )));
    }

    // A view's elements lie at its strides; the program reads them at their row-major positions.
    // An axis of one element is stepped through by no stride, whatever it states.
    let contiguous = |shape: &[usize], strides: &[usize]| {
        let mut step = 1;
        for (&extent, &stride) in shape.iter().zip(strides).rev() {
            if extent != 1 && stride != step {
                return false;
            }
            step *= extent;
        }
        shape.len() == strides.len()
    };
    for (name, shape, strides) in [
        ("sample", sample, sample_strides),
        ("velocity", velocity, velocity_strides),
        ("levels", levels, levels_strides),
    ] {
        if !contiguous(shape, strides) {
            return Err(Error::new(format!(
                "euler_step reads its {name} as a contiguous array, and it is a view of \
                 {shape:?} at strides {strides:?}"
            )));
        }
    }
    Ok(())
}

impl Kernel<EulerStep> for BuiltinEulerStep {
    fn launch(&self, a: EulerStepArgs<'_>) -> Result<()> {
        // The flow-matching Euler step:
        // `out = sample + velocity * (sigma - sigma_next)` accumulated in FP32, the two levels
        // read from `sigmas` on the device.
        const BLOCK: usize = 1024;
        let shape = a.sample.shape();
        euler_operands(
            (&shape, &a.sample.strides()),
            (&a.velocity.shape(), &a.velocity.strides()),
            (&a.sigmas.shape(), &a.sigmas.strides(), a.sigmas.dtype()),
        )?;
        let mut out = Tensor::temporary(&shape, a.sample.dtype());
        let count = numel(&shape);
        if count > 0 {
            // No fused multiply-add: the velocity's product rounds before the sum, as the scaled
            // step's `alpha * source` does before its add.
            let constants: [Constant; 8] = [
                ("out_ptr", ptr_unaligned(out.dtype())),
                ("sample_ptr", ptr_unaligned(a.sample.dtype())),
                ("velocity_ptr", ptr_unaligned(a.velocity.dtype())),
                ("sigmas_ptr", ptr_unaligned(DType::F32)),
                ("elements", I64_ARG),
                ("BLOCK", Value::from(BLOCK)),
                ("num_warps", Value::Integer(8)),
                ("enable_fp_fusion", Value::Bool(false)),
            ];
            let program = compute::module(EULER_STEP_SOURCE, &constants)?;
            compute::launch(
                &program,
                Grid::linear(count.div_ceil(BLOCK)),
                &mut [
                    Arg::Write(&mut out),
                    Arg::Read(a.sample),
                    Arg::Read(a.velocity),
                    Arg::Read(a.sigmas),
                    Arg::from(count),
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
        // The flow-matching scaling of the initial noise:
        // `out = sample + sample * (sigma - 1.0)` accumulated in FP32.
        let mut out = Tensor::temporary(&a.sample.shape(), a.sample.dtype());
        copy(a.sample, &mut out)?;
        launch_scaled_add(&mut out, a.sample, a.sigma - 1.0, 1.0)?;
        *a.out = out;
        Ok(())
    }
}

struct BuiltinAddNoise;
impl Kernel<AddNoise> for BuiltinAddNoise {
    fn launch(&self, a: AddNoiseArgs<'_>) -> Result<()> {
        // The flow-matching noising:
        // `out = t * sample + (1 - t) * noise` accumulated in FP32.
        let mut out = Tensor::temporary(&a.sample.shape(), a.sample.dtype());
        copy(a.sample, &mut out)?;
        launch_scaled_add(&mut out, a.noise, 1.0 - a.t, a.t)?;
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
                    Arg::from(columns),
                    Arg::from(a.eps),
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
            copy(a.hidden, &mut residual)?;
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
                    Arg::from(a.eps),
                    Arg::from(scale_width),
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
                    Arg::from(a.eps),
                    Arg::from(scale_width),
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
                    // No absolute maximum is returned: the kernel stores no partials, so its
                    // pointer is null.
                    Arg::from(0),
                    Arg::from(elements),
                    Arg::from(stride),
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
            Arg::from(tokens),
            Arg::from(a.eps),
        ];
        if narrowed {
            arguments.push(Arg::from(rotated));
        }
        compute::launch(&program, Grid::linear(programs), &mut arguments)?;
        base::copy(a.query.handle(), q_out.handle())?;
        base::copy(a.key.handle(), k_out.handle())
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
                Arg::from(tokens),
            ];
            if narrowed {
                arguments.push(Arg::from(rotated));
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
    register::kernel::<ModulatedRmsNorm>("", BuiltinModulatedRmsNorm);
    register::kernel::<ModulatedRmsNormResidual>("", BuiltinModulatedRmsNormResidual);
    register::kernel::<GatedResidual>("", BuiltinGatedResidual);
    attention::register();
    register::kernel::<RopeFrequencies>("", BuiltinRopeFrequencies);
    register::kernel::<RotaryFactors>("", BuiltinRotaryFactors);
    register::kernel::<Sinusoidal>("", BuiltinSinusoidal);
    register::kernel::<EulerStep>("", BuiltinEulerStep);
    register::kernel::<ScaleNoise>("", BuiltinScaleNoise);
    register::kernel::<AddNoise>("", BuiltinAddNoise);
    register::kernel::<RmsNormAs>("", BuiltinRmsNormAs);
    register::kernel::<ScaledResidualRmsNorm>("", BuiltinScaledResidualRmsNorm);
    register::kernel::<ScaledResidualLayerNorm>("", BuiltinScaledResidualLayerNorm);
    register::kernel::<ValueFirstSwiglu>("", BuiltinValueFirstSwiglu);
    register::kernel::<QkRmsRope>("", BuiltinQkRmsRope);
    media::register();
    register::kernel::<LayerNorm>("", BuiltinLayerNorm);
    register::kernel::<ApplyRotaryEmb>("", BuiltinApplyRotaryEmb);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `euler_step` reads contiguous operands of one shape and `[2]` FP32 levels, an axis of one
    /// element at any stride; a strided or transposed view, a velocity of another shape and
    /// levels of another type or extent are refused, naming what is wrong.
    #[test]
    fn the_euler_step_refuses_operands_it_would_misread() {
        let levels = (&[2][..], &[1][..], DType::F32);
        let refused = |sample: (&[usize], &[usize]), velocity: (&[usize], &[usize])| {
            euler_operands(sample, velocity, levels)
                .unwrap_err()
                .to_string()
        };

        let rows = (&[4, 8][..], &[8, 1][..]);
        assert!(euler_operands(rows, rows, levels).is_ok());
        let unit_axis = (&[1, 8][..], &[96, 1][..]);
        assert!(euler_operands(unit_axis, unit_axis, levels).is_ok());

        // Every other row of a larger buffer, and a transposed view.
        assert!(refused((&[4, 8], &[16, 1]), rows).contains("sample"));
        assert!(refused(rows, (&[4, 8], &[1, 4])).contains("velocity"));
        assert!(refused(rows, (&[8, 4], &[4, 1])).contains("one shape"));

        let wrong_levels =
            |levels: (&[usize], &[usize], DType)| euler_operands(rows, rows, levels).is_err();
        assert!(wrong_levels((&[2], &[1], DType::Bf16)));
        assert!(wrong_levels((&[3], &[1], DType::F32)));
        assert!(wrong_levels((&[2], &[2], DType::F32)));
    }
}
