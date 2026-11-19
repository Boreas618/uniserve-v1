//! The kernels of `ops::modulation`'s operators: the indexed RMS modulation, one Triton program per
//! activation row, and the gated residual, one program per tile of the flat activation.

use ops::compute::{self, Arg, File, Source, Value};
use ops::modulation::{self, GatedResidual, GatedResidualArgs, ModulatedRmsNorm};
use ops::{Error, Kernel, LaunchGrid, Operand, Registry, Result};
use tensor::DType;

use crate::triton::{extent, pointer};

/// `modulated_rms_norm`'s Triton program: one program normalizes, modulates and stores one row.
const MODULATED_RMS_NORM: Source = Source::Triton {
    files: &[File {
        path: "modulated_rms_norm.py",
        text: include_str!("modulated_rms_norm.py"),
    }],
    module: "modulated_rms_norm",
    kernel: "_modulated_rms_kernel",
};

/// `gated_residual`'s Triton program: elementwise over the flat activation.
const GATED_RESIDUAL: Source = Source::Triton {
    files: &[File {
        path: "gated_residual.py",
        text: include_str!("gated_residual.py"),
    }],
    module: "gated_residual",
    kernel: "_gated_residual_kernel",
};

/// The widest row the modulation program reduces, in elements: one program holds a whole row in
/// its registers.
const MAX_WIDTH: u64 = 32768;

/// The elements one `gated_residual` program traverses.
const GATED_BLOCK: u64 = 1024;

pub(crate) fn register(registry: &mut Registry) {
    registry.kernel::<ModulatedRmsNorm, _>(crate::PACKAGE, "", ModulatedRmsNormTriton);
    registry.kernel::<GatedResidual, _>(crate::PACKAGE, "", GatedResidualTriton);
}

/// Refuses a `[parameters, width]` modulation table that is not `dtype` rows of `width`, or whose
/// rows are further apart than the kernel's 32-bit stride.
fn table(
    operator: &'static str,
    name: &str,
    view: &Operand,
    dtype: DType,
    width: u64,
) -> Result<()> {
    view.require_rank(operator, 2)?;
    view.require_row(operator, dtype, width)?;
    if view.stride(0) > i32::MAX as u64 {
        return Err(Error::argument(
            operator,
            format!(
                "the {name} rows are {} elements apart, beyond the kernel's int32",
                view.stride(0)
            ),
        ));
    }
    Ok(())
}

/// The row stride of a modulation table as the kernel reads it, and its launch type: aligned when
/// it is a multiple of sixteen elements, as a chunked shift, scale and gate table's is.
fn stride(view: &Operand) -> (i32, Value) {
    let stride = view.stride(0);
    (stride as i32, extent(stride))
}

/// `modulated_rms_norm` on its Triton program.
struct ModulatedRmsNormTriton;

impl Kernel<ModulatedRmsNorm> for ModulatedRmsNormTriton {
    fn launch(&self, args: modulation::Args) -> Result<()> {
        const NAME: &str = "modulated_rms_norm";

        let dtype = args.value.dtype;
        let output = args.out.dtype;
        let indices = args.row_indices.dtype;
        if !dtype.is_float() {
            return Err(Error::argument(
                NAME,
                format!(
                    "{} is not a floating activation type",
                    ops::abi::name(dtype)
                ),
            ));
        }
        args.value.require_rank(NAME, 2)?;
        let width = args.value.last();
        if width == 0 || width > MAX_WIDTH {
            return Err(Error::argument(
                NAME,
                format!("a row of {width} elements is outside the kernel's 1..={MAX_WIDTH}"),
            ));
        }
        args.value.require_row(NAME, dtype, width)?;
        let rows = args.value.dim(0);
        let activation = [rows, width];

        args.weight.require_shape(NAME, &[width])?;
        args.weight.require_row(NAME, dtype, width)?;
        args.row_indices.require_shape(NAME, &[rows])?;
        args.row_indices.require_row(NAME, indices, rows)?;
        if !matches!(indices, DType::U32 | DType::I32 | DType::I64) {
            return Err(Error::argument(
                NAME,
                format!(
                    "{} row indices are not an index type",
                    ops::abi::name(indices)
                ),
            ));
        }
        table(NAME, "shift", &args.shift, dtype, width)?;
        table(NAME, "scale", &args.scale, dtype, width)?;

        match (&args.update, &args.gate) {
            (Some(update), Some(gate)) => {
                update.require_shape(NAME, &activation)?;
                update.require_row(NAME, dtype, width)?;
                table(NAME, "gate", gate, dtype, width)?;
            }
            (None, None) => {}
            _ => {
                return Err(Error::argument(
                    NAME,
                    "an update needs its gate and a gate needs its update".to_owned(),
                ));
            }
        }

        args.out.require_shape(NAME, &activation)?;
        args.out.require_row(NAME, output, width)?;
        if !matches!(
            output,
            DType::BF16 | DType::F16 | DType::F32 | DType::F8E4M3
        ) {
            return Err(Error::argument(
                NAME,
                format!("a {} output is not written", ops::abi::name(output)),
            ));
        }
        if let Some(retain) = &args.retain {
            retain.require_shape(NAME, &activation)?;
            retain.require_row(NAME, output, width)?;
        }
        // An E4M3 output carries one dequantization scale per row, and only it does.
        let scaled = output == DType::F8E4M3;
        match (&args.output_scale, scaled) {
            (Some(scale), true) => {
                scale.require_shape(NAME, &[rows])?;
                scale.require_row(NAME, DType::F32, rows)?;
            }
            (None, false) => {}
            (None, true) => {
                return Err(Error::argument(
                    NAME,
                    "an E4M3 output needs its per-row dequantization scale".to_owned(),
                ));
            }
            (Some(_), false) => {
                return Err(Error::argument(
                    NAME,
                    format!(
                        "a dequantization scale was given for a {} output",
                        ops::abi::name(output)
                    ),
                ));
            }
        }

        // A table absent from the call is never dereferenced; its slot takes an address already
        // in the launch, and a gate stride of zero.
        let (shift_stride, shift_type) = stride(&args.shift);
        let (scale_stride, scale_type) = stride(&args.scale);
        let (gate_stride, gate_type) = args.gate.as_ref().map_or((0, extent(0)), stride);
        let update = args.update.as_ref().unwrap_or(&args.value);
        let gate = args.gate.as_ref().unwrap_or(&args.shift);
        let output_scale = args.output_scale.as_ref().unwrap_or(&args.out);
        let retain = args.retain.as_ref().unwrap_or(&args.out);

        // Every operand is a region's tensor or a weight, whose rows start on sixteen-byte bounds.
        // Every intermediate rounds to the activation type as the eager expression does, so no
        // multiply-add may fuse two roundings into one.
        let block = width.next_power_of_two();
        let module = compute::module(
            &MODULATED_RMS_NORM,
            &[
                ("hidden_ptr", pointer(dtype, true)),
                ("update_ptr", pointer(dtype, true)),
                ("gate_ptr", pointer(dtype, true)),
                ("weight_ptr", pointer(dtype, true)),
                ("shift_ptr", pointer(dtype, true)),
                ("scale_ptr", pointer(dtype, true)),
                ("row_indices_ptr", pointer(indices, true)),
                ("output_ptr", pointer(output, true)),
                ("output_scale_ptr", pointer(DType::F32, false)),
                ("retain_ptr", pointer(output, true)),
                ("gate_row_stride", gate_type),
                ("shift_row_stride", shift_type),
                ("scale_row_stride", scale_type),
                ("WIDTH", width.into()),
                ("BLOCK", block.into()),
                ("EPS", args.epsilon.into()),
                ("HAS_UPDATE", args.update.is_some().into()),
                ("FP8_OUTPUT", scaled.into()),
                ("RETAIN", args.retain.is_some().into()),
                ("num_warps", (if width >= 2048 { 8_i64 } else { 4 }).into()),
                ("enable_fp_fusion", false.into()),
            ],
        )?;

        compute::launch(
            &module,
            LaunchGrid::linear(rows)?,
            &mut [
                Arg::Read(&args.value),
                Arg::Write(update),
                Arg::Read(gate),
                Arg::Read(&args.weight),
                Arg::Read(&args.shift),
                Arg::Read(&args.scale),
                Arg::Read(&args.row_indices),
                Arg::Write(&args.out),
                Arg::Write(output_scale),
                Arg::Write(retain),
                Arg::I32(gate_stride),
                Arg::I32(shift_stride),
                Arg::I32(scale_stride),
            ],
        )
    }
}

/// `gated_residual` on its Triton program.
struct GatedResidualTriton;

impl Kernel<GatedResidual> for GatedResidualTriton {
    fn launch(&self, args: GatedResidualArgs) -> Result<()> {
        const NAME: &str = "gated_residual";

        let dtype = args.hidden.dtype;
        let indices = args.row_indices.dtype;
        args.hidden.require_rank(NAME, 2)?;
        let width = args.hidden.last();
        args.hidden.require_row(NAME, dtype, width)?;
        let rows = args.hidden.dim(0);

        args.update.require_shape(NAME, &[rows, width])?;
        args.update.require_row(NAME, dtype, width)?;
        table(NAME, "gate", &args.gate, dtype, width)?;
        args.row_indices.require_shape(NAME, &[rows])?;
        args.row_indices.require_row(NAME, indices, rows)?;
        let (gate_stride, gate_type) = stride(&args.gate);

        // The width is compiled in, since every lane recovers its row from it; the row count is
        // the one thing a request changes. The gated product rounds before the residual sum, so
        // the two must not fuse into one rounding.
        let module = compute::module(
            &GATED_RESIDUAL,
            &[
                ("hidden_ptr", pointer(dtype, true)),
                ("update_ptr", pointer(dtype, true)),
                ("gate_ptr", pointer(dtype, true)),
                ("row_indices_ptr", pointer(indices, true)),
                ("gate_row_stride", gate_type),
                ("rows", Value::of("i64")),
                ("WIDTH", width.into()),
                ("BLOCK", GATED_BLOCK.into()),
                ("num_warps", 4_i64.into()),
                ("enable_fp_fusion", false.into()),
            ],
        )?;

        compute::launch(
            &module,
            LaunchGrid::covering(rows * width, GATED_BLOCK)?,
            &mut [
                Arg::Read(&args.hidden),
                Arg::Write(&args.update),
                Arg::Read(&args.gate),
                Arg::Read(&args.row_indices),
                Arg::I32(gate_stride),
                Arg::I64(rows as i64),
            ],
        )
    }
}
