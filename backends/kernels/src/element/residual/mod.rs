//! The residual stream's kernels: Triton programs that fold a scaled update into the residual and
//! normalize the rows that follow, and the two in-place blends.
//!
//! The normalizing programs load a whole row (at most [`MAX_WIDTH`] elements) per program and
//! compile the row width in; the residual is one element type with the learned vectors, the
//! update and the normalized rows another (the activation type), each pointer typed by its own.
//! A call that records each row's largest normalized magnitude takes the program that writes it.

use ops::compute::{self, Arg, Constant, File, Source, Value};
use ops::residual::{
    ScaledAdd, ScaledAddArgs, ScaledResidual, ScaledResidualArgs, ScaledResidualLayerNorm,
    ScaledResidualLayerNormArgs, ScaledResidualRmsNorm, ScaledResidualRmsNormArgs, SigmoidGatedAdd,
    SigmoidGatedAddArgs, WeightedRmsNorm, WeightedRmsNormArgs,
};
use ops::{Error, Kernel, LaunchGrid, Operand, Registry, Result};
use tensor::DType;

use crate::triton::row_tile;
use crate::triton::{extent, pointer};

/// The widest row the normalizing programs reduce, in elements.
const MAX_WIDTH: u64 = 32768;

/// The elements one program of an elementwise blend traverses.
const BLOCK: u64 = 1024;

/// The source file of `name`, a Python module of this directory.
macro_rules! source {
    ($name:literal, $kernel:expr) => {
        Source::Triton {
            files: &[File {
                path: concat!($name, ".py"),
                text: include_str!(concat!($name, ".py")),
            }],
            module: $name,
            kernel: $kernel,
        }
    };
}

/// `weighted_rms_norm`'s program, and the one that also records each row's magnitude.
const WEIGHTED_RMS_NORM: [Source; 2] = [
    source!("weighted_rms_norm", "_weighted_rms_norm_kernel"),
    source!("weighted_rms_norm", "_weighted_rms_norm_absmax_kernel"),
];

/// `scaled_residual_rms_norm`'s program, and the one that also records each row's magnitude.
const SCALED_RESIDUAL_RMS_NORM: [Source; 2] = [
    source!(
        "scaled_residual_rms_norm",
        "_scaled_residual_rms_norm_kernel"
    ),
    source!(
        "scaled_residual_rms_norm",
        "_scaled_residual_rms_norm_absmax_kernel"
    ),
];

/// `scaled_residual_layer_norm`'s program, and the one that also records each row's magnitude.
const SCALED_RESIDUAL_LAYER_NORM: [Source; 2] = [
    source!(
        "scaled_residual_layer_norm",
        "_scaled_residual_layer_norm_kernel"
    ),
    source!(
        "scaled_residual_layer_norm",
        "_scaled_residual_layer_norm_absmax_kernel"
    ),
];

const SCALED_RESIDUAL: Source = source!("scaled_residual", "_scaled_residual_kernel");
const SIGMOID_GATED_ADD: Source = source!("sigmoid_gated_add", "_sigmoid_gated_add_kernel");
const SCALED_ADD: Source = source!("scaled_add", "_scaled_add_kernel");

pub(crate) fn register(registry: &mut Registry) {
    registry.kernel::<WeightedRmsNorm, _>(crate::PACKAGE, "", WeightedRmsNormTriton);
    registry.kernel::<ScaledResidualRmsNorm, _>(crate::PACKAGE, "", ScaledResidualRmsNormTriton);
    registry.kernel::<ScaledResidualLayerNorm, _>(
        crate::PACKAGE,
        "",
        ScaledResidualLayerNormTriton,
    );
    registry.kernel::<ScaledResidual, _>(crate::PACKAGE, "", ScaledResidualTriton);
    registry.kernel::<SigmoidGatedAdd, _>(crate::PACKAGE, "", SigmoidGatedAddTriton);
    registry.kernel::<ScaledAdd, _>(crate::PACKAGE, "", ScaledAddTriton);
}

/// The row width a normalizing program reduces, refused outside `1..=MAX_WIDTH`.
fn normalized_width(operator: &'static str, columns: u64) -> Result<u64> {
    if columns == 0 || columns > MAX_WIDTH {
        return Err(Error::argument(
            operator,
            format!("a row of {columns} elements is outside the kernel's 1..={MAX_WIDTH}"),
        ));
    }
    Ok(columns)
}

/// The warps of a normalizing program: eight once a row reaches 2048 elements, four below.
fn width_warps(columns: u64) -> i64 {
    if columns >= 2048 { 8 } else { 4 }
}

/// A per-channel scale, or one factor for every channel: `[columns]` or `[1]`, of `dtype`. The
/// width is a launch argument, so both forms are one module.
fn scale_width(operator: &'static str, scale: &Operand, dtype: DType, columns: u64) -> Result<u32> {
    let width = scale.numel();
    if scale.rank() != 1 || (width != 1 && width != columns) {
        return Err(Error::argument(
            operator,
            format!(
                "expected a scale of {columns} channels or one broadcast factor, found {} \
                 elements in {} dimensions",
                width,
                scale.rank()
            ),
        ));
    }
    scale.require_row(operator, dtype, width)?;
    Ok(width as u32)
}

/// Refuses a magnitude buffer that is not one FP32 entry per row.
fn magnitudes(operator: &'static str, partials: Option<&Operand>, rows: u64) -> Result<()> {
    if let Some(partials) = partials {
        partials.require_shape(operator, &[rows])?;
        partials.require_row(operator, DType::F32, rows)?;
    }
    Ok(())
}

/// Refuses an update bias that is not one vector of the row width of `dtype`.
fn update_bias(
    operator: &'static str,
    bias: Option<&Operand>,
    dtype: DType,
    columns: u64,
) -> Result<()> {
    if let Some(bias) = bias {
        bias.require_shape(operator, &[columns])?;
        bias.require_row(operator, dtype, columns)?;
    }
    Ok(())
}

/// Refuses a residual and an update that are not rows of one count and of the width, in the
/// residual's and the activation's types.
fn residual_rows(
    operator: &'static str,
    hidden: &Operand,
    update: &Operand,
    columns: u64,
) -> Result<u64> {
    for (name, view, dtype) in [
        ("residual", hidden, hidden.dtype),
        ("update", update, update.dtype),
    ] {
        view.require_rank(operator, 2)?;
        view.require_row(operator, dtype, columns)?;
        if view.dim(0) != hidden.dim(0) {
            return Err(Error::argument(
                operator,
                format!("the {name} holds {} rows", view.dim(0)),
            ));
        }
    }
    Ok(hidden.dim(0))
}

/// `weighted_rms_norm` on its Triton programs.
struct WeightedRmsNormTriton;

impl Kernel<WeightedRmsNorm> for WeightedRmsNormTriton {
    fn launch(&self, args: WeightedRmsNormArgs) -> Result<()> {
        const NAME: &str = "weighted_rms_norm";

        let dtype = args.x.dtype;
        let activation = args.out.dtype;
        let columns = normalized_width(NAME, args.x.last())?;
        args.x.require_rank(NAME, 2)?;
        args.x.require_row(NAME, dtype, columns)?;
        let rows = args.x.dim(0);
        args.weight.require_shape(NAME, &[columns])?;
        args.weight.require_row(NAME, dtype, columns)?;
        args.out.require_dims(NAME, args.x.dims())?;
        args.out.require_row(NAME, activation, columns)?;
        magnitudes(NAME, args.partials.as_ref(), rows)?;

        let mut constants: Vec<Constant> = vec![
            ("hidden_ptr", pointer(dtype, false)),
            ("weight_ptr", pointer(dtype, false)),
            ("output_ptr", pointer(activation, false)),
        ];
        if args.partials.is_some() {
            constants.push(("partials_ptr", Value::of("*fp32")));
        }
        constants.extend([
            ("eps", Value::of("fp32")),
            ("WIDTH", columns.into()),
            ("BLOCK", row_tile(columns).into()),
            ("num_warps", width_warps(columns).into()),
        ]);
        let module = compute::module(
            &WEIGHTED_RMS_NORM[usize::from(args.partials.is_some())],
            &constants,
        )?;

        let mut arguments = vec![
            Arg::Read(&args.x),
            Arg::Read(&args.weight),
            Arg::Write(&args.out),
        ];
        if let Some(partials) = &args.partials {
            arguments.push(Arg::Write(partials));
        }
        arguments.push(Arg::F32(args.eps));
        compute::launch(&module, LaunchGrid::linear(rows)?, &mut arguments)
    }
}

/// `scaled_residual_rms_norm` on its Triton programs.
struct ScaledResidualRmsNormTriton;

impl Kernel<ScaledResidualRmsNorm> for ScaledResidualRmsNormTriton {
    fn launch(&self, args: ScaledResidualRmsNormArgs) -> Result<()> {
        const NAME: &str = "scaled_residual_rms_norm";

        let dtype = args.hidden.dtype;
        let activation = args.update.dtype;
        let columns = normalized_width(NAME, args.hidden.last())?;
        let rows = residual_rows(NAME, &args.hidden, &args.update, columns)?;
        update_bias(NAME, args.update_bias.as_ref(), dtype, columns)?;
        let width = scale_width(NAME, &args.scale, dtype, columns)?;
        args.weight.require_shape(NAME, &[columns])?;
        args.weight.require_row(NAME, dtype, columns)?;
        args.out.require_dims(NAME, args.hidden.dims())?;
        args.out.require_row(NAME, activation, columns)?;
        magnitudes(NAME, args.partials.as_ref(), rows)?;

        let mut constants: Vec<Constant> = vec![
            ("hidden_ptr", pointer(dtype, false)),
            ("update_ptr", pointer(activation, false)),
            ("update_bias_ptr", pointer(dtype, false)),
            ("scale_ptr", pointer(dtype, false)),
            ("weight_ptr", pointer(dtype, false)),
            ("output_ptr", pointer(activation, false)),
        ];
        if args.partials.is_some() {
            constants.push(("partials_ptr", Value::of("*fp32")));
        }
        constants.extend([
            ("eps", Value::of("fp32")),
            ("scale_width", Value::of("u32")),
            ("HAS_UPDATE_BIAS", args.update_bias.is_some().into()),
            ("WIDTH", columns.into()),
            ("BLOCK", row_tile(columns).into()),
            ("num_warps", width_warps(columns).into()),
            // The sum and the scale are rounded as the eager expression rounds them, never fused
            // into one multiply-add.
            ("enable_fp_fusion", false.into()),
        ]);
        let source = &SCALED_RESIDUAL_RMS_NORM[usize::from(args.partials.is_some())];
        let module = compute::module(source, &constants)?;

        // Without a bias the bias slot holds the update's address, which the program never reads.
        let bias = args.update_bias.as_ref().unwrap_or(&args.update);
        let mut arguments = vec![
            Arg::Write(&args.hidden),
            Arg::Read(&args.update),
            Arg::Read(bias),
            Arg::Read(&args.scale),
            Arg::Read(&args.weight),
            Arg::Write(&args.out),
        ];
        if let Some(partials) = &args.partials {
            arguments.push(Arg::Write(partials));
        }
        arguments.extend([Arg::F32(args.eps), Arg::U32(width)]);
        compute::launch(&module, LaunchGrid::linear(rows)?, &mut arguments)
    }
}

/// `scaled_residual_layer_norm` on its Triton programs.
struct ScaledResidualLayerNormTriton;

impl Kernel<ScaledResidualLayerNorm> for ScaledResidualLayerNormTriton {
    fn launch(&self, args: ScaledResidualLayerNormArgs) -> Result<()> {
        const NAME: &str = "scaled_residual_layer_norm";

        let dtype = args.hidden.dtype;
        let activation = args.update.dtype;
        let columns = normalized_width(NAME, args.hidden.last())?;
        let rows = residual_rows(NAME, &args.hidden, &args.update, columns)?;
        update_bias(NAME, args.update_bias.as_ref(), dtype, columns)?;
        let width = scale_width(NAME, &args.scale, dtype, columns)?;
        for view in [&args.weight, &args.bias] {
            view.require_shape(NAME, &[columns])?;
            view.require_row(NAME, dtype, columns)?;
        }
        args.out.require_dims(NAME, args.hidden.dims())?;
        args.out.require_row(NAME, activation, columns)?;
        magnitudes(NAME, args.partials.as_ref(), rows)?;

        let mut constants: Vec<Constant> = vec![
            ("hidden_ptr", pointer(dtype, false)),
            ("update_ptr", pointer(activation, false)),
            ("update_bias_ptr", pointer(dtype, false)),
            ("scale_ptr", pointer(dtype, false)),
            ("weight_ptr", pointer(dtype, false)),
            ("bias_ptr", pointer(dtype, false)),
            ("output_ptr", pointer(activation, false)),
        ];
        if args.partials.is_some() {
            constants.push(("partials_ptr", Value::of("*fp32")));
        }
        constants.extend([
            ("eps", Value::of("fp32")),
            ("scale_width", Value::of("u32")),
            ("HAS_UPDATE_BIAS", args.update_bias.is_some().into()),
            ("WIDTH", columns.into()),
            ("BLOCK", row_tile(columns).into()),
            ("num_warps", width_warps(columns).into()),
            // The sum and the scale are rounded as the eager expression rounds them, never fused
            // into one multiply-add.
            ("enable_fp_fusion", false.into()),
        ]);
        let source = &SCALED_RESIDUAL_LAYER_NORM[usize::from(args.partials.is_some())];
        let module = compute::module(source, &constants)?;

        // Without a bias the bias slot holds the update's address, which the program never reads.
        let bias = args.update_bias.as_ref().unwrap_or(&args.update);
        let mut arguments = vec![
            Arg::Read(&args.hidden),
            Arg::Read(&args.update),
            Arg::Read(bias),
            Arg::Read(&args.scale),
            Arg::Read(&args.weight),
            Arg::Read(&args.bias),
            Arg::Write(&args.out),
        ];
        if let Some(partials) = &args.partials {
            arguments.push(Arg::Write(partials));
        }
        arguments.extend([Arg::F32(args.eps), Arg::U32(width)]);
        compute::launch(&module, LaunchGrid::linear(rows)?, &mut arguments)
    }
}

/// `scaled_residual` on its Triton program.
struct ScaledResidualTriton;

impl Kernel<ScaledResidual> for ScaledResidualTriton {
    fn launch(&self, args: ScaledResidualArgs) -> Result<()> {
        const NAME: &str = "scaled_residual";

        let dtype = args.hidden.dtype;
        let columns = args.hidden.last();
        if columns == 0 {
            return Err(Error::argument(NAME, "a row of zero elements adds nothing"));
        }
        for (name, view) in [("residual", &args.hidden), ("update", &args.update)] {
            view.require_rank(NAME, 2)?;
            view.require_row(NAME, dtype, columns)?;
            if view.dims() != args.hidden.dims() {
                return Err(Error::argument(
                    NAME,
                    format!("the {name} does not have the residual's shape"),
                ));
            }
        }
        update_bias(NAME, args.update_bias.as_ref(), dtype, columns)?;
        // The program reads the scale of each element's channel (`WIDTH` compiled in): one factor
        // per channel, never a broadcast one.
        args.scale.require_shape(NAME, &[columns])?;
        args.scale.require_row(NAME, dtype, columns)?;
        let elements = args.hidden.numel();
        let count = i32::try_from(elements).map_err(|_| {
            Error::argument(
                NAME,
                format!("{elements} elements do not fit the kernel's int32 count"),
            )
        })?;

        // Rows of a multiple of sixteen elements keep every operand and the count on sixteen-element
        // bounds, which the module may then assume.
        let whole = columns.is_multiple_of(16);
        let module = compute::module(
            &SCALED_RESIDUAL,
            &[
                ("hidden_ptr", pointer(dtype, whole)),
                ("update_ptr", pointer(dtype, whole)),
                ("update_bias_ptr", pointer(dtype, whole)),
                ("scale_ptr", pointer(dtype, whole)),
                (
                    "elements",
                    if whole {
                        Value::aligned("i32")
                    } else {
                        Value::of("i32")
                    },
                ),
                ("HAS_UPDATE_BIAS", args.update_bias.is_some().into()),
                ("WIDTH", columns.into()),
                ("BLOCK", BLOCK.into()),
                ("num_warps", 4_i64.into()),
                ("enable_fp_fusion", false.into()),
            ],
        )?;

        let bias = args.update_bias.as_ref().unwrap_or(&args.update);
        compute::launch(
            &module,
            LaunchGrid::covering(elements, BLOCK)?,
            &mut [
                Arg::Write(&args.hidden),
                Arg::Read(&args.update),
                Arg::Read(bias),
                Arg::Read(&args.scale),
                Arg::I32(count),
            ],
        )
    }
}

/// `sigmoid_gated_add` on its Triton program.
struct SigmoidGatedAddTriton;

impl Kernel<SigmoidGatedAdd> for SigmoidGatedAddTriton {
    fn launch(&self, args: SigmoidGatedAddArgs) -> Result<()> {
        const NAME: &str = "sigmoid_gated_add";

        let dtype = args.target.dtype;
        let columns = args.target.last();
        if columns == 0 {
            return Err(Error::argument(NAME, "a row of zero elements adds nothing"));
        }
        args.target.require_rank(NAME, 2)?;
        let rows = args.target.dim(0);
        for (name, view, width) in [
            ("target", &args.target, columns),
            ("update", &args.update, columns),
        ] {
            view.require_shape(NAME, &[rows, width])
                .map_err(|error| Error::argument(NAME, format!("{name}: {error}")))?;
            view.require_row(NAME, dtype, width)
                .map_err(|error| Error::argument(NAME, format!("{name}: {error}")))?;
            if view.stride(0) != width {
                return Err(Error::argument(
                    NAME,
                    format!("the {name} rows are not contiguous"),
                ));
            }
        }
        args.gate
            .require_shape(NAME, &[rows, 1])
            .and_then(|()| args.gate.require_row(NAME, dtype, 1))
            .map_err(|error| Error::argument(NAME, format!("gate: {error}")))?;
        let gate_stride = args.gate.stride(0);
        if rows * columns > i32::MAX as u64 {
            return Err(Error::argument(
                NAME,
                "the rows span more elements than the kernel's 32-bit offsets address",
            ));
        }

        // One program traverses one row's block of at most `BLOCK` elements.
        let block = row_tile(columns).min(BLOCK);
        let module = compute::module(
            &SIGMOID_GATED_ADD,
            &[
                ("target_ptr", pointer(dtype, true)),
                ("update_ptr", pointer(dtype, true)),
                ("gate_ptr", pointer(dtype, false)),
                ("columns", extent(columns)),
                ("gate_stride", Value::of("i64")),
                ("BLOCK", block.into()),
                ("num_warps", 4_i64.into()),
            ],
        )?;

        compute::launch(
            &module,
            LaunchGrid::new([columns.div_ceil(block), rows, 1])?,
            &mut [
                Arg::Write(&args.target),
                Arg::Read(&args.update),
                Arg::Read(&args.gate),
                Arg::U32(columns as u32),
                Arg::I64(gate_stride as i64),
            ],
        )
    }
}

/// `scaled_add` on its Triton program.
struct ScaledAddTriton;

impl Kernel<ScaledAdd> for ScaledAddTriton {
    fn launch(&self, args: ScaledAddArgs) -> Result<()> {
        const NAME: &str = "scaled_add";

        // The width is the operands' own: the kernel takes the extent as an `i64` and changes no
        // compiled code with it, so one module covers every clip length.
        args.target.require_rank(NAME, 2)?;
        args.source.require_rank(NAME, 2)?;
        if args.source.dims() != args.target.dims() {
            return Err(Error::argument(
                NAME,
                "the source does not have the target's shape",
            ));
        }
        let elements = args.target.numel();
        // A call over no elements has nothing to add, which the refusal says rather than the
        // grid's empty launch.
        if elements == 0 {
            return Err(Error::argument(NAME, "a blend of no elements adds nothing"));
        }
        let count = i64::try_from(elements).map_err(|_| {
            Error::argument(
                NAME,
                format!("{elements} elements do not fit the kernel's int64 count"),
            )
        })?;

        let module = compute::module(
            &SCALED_ADD,
            &[
                ("target_ptr", pointer(args.target.dtype, false)),
                ("source_ptr", pointer(args.source.dtype, false)),
                ("alpha", Value::of("fp32")),
                ("beta", Value::of("fp32")),
                ("elements", Value::of("i64")),
                ("BLOCK", BLOCK.into()),
                ("num_warps", 8_i64.into()),
            ],
        )?;

        compute::launch(
            &module,
            LaunchGrid::covering(elements, BLOCK)?,
            &mut [
                Arg::Write(&args.target),
                Arg::Read(&args.source),
                Arg::F32(args.alpha),
                Arg::F32(args.beta),
                Arg::I64(count),
            ],
        )
    }
}

#[cfg(test)]
mod tests {
    use ops::Operand;
    use ops::residual::{
        ScaledAdd, ScaledAddArgs, ScaledResidual, ScaledResidualArgs, ScaledResidualRmsNorm,
        ScaledResidualRmsNormArgs,
    };
    use platform::DevicePtr;
    use tensor::DType;

    fn view(dtype: DType, dims: &[u64]) -> Operand {
        Operand::new(DevicePtr::from_address(0x1000), dtype, dims)
    }

    fn blend(target: Operand, source: Operand) -> ScaledAddArgs {
        ScaledAddArgs {
            target,
            source,
            alpha: 0.5,
            beta: 1.0,
        }
    }

    /// The count's type is the arithmetic's: the kernel computes every offset in `int64`, so a
    /// call past `i32::MAX` elements is a call of this operator, not a refusal.
    #[test]
    fn a_blend_past_the_int32_count_is_a_call() {
        const WIDEST_ENCODER_ROW: u64 = 2_246_049_792;

        let args = blend(
            view(DType::BF16, &[1, WIDEST_ENCODER_ROW]),
            view(DType::F32, &[1, WIDEST_ENCODER_ROW]),
        );
        crate::testing::meta(|| ops::call::<ScaledAdd>(args)).unwrap();
    }

    #[test]
    fn a_blend_takes_two_operands_of_one_shape() {
        let fine = blend(view(DType::BF16, &[2, 64]), view(DType::F32, &[2, 64]));
        crate::testing::meta(|| ops::call::<ScaledAdd>(fine)).unwrap();

        let rows = blend(view(DType::BF16, &[2, 64]), view(DType::F32, &[1, 64]));
        assert!(crate::testing::meta(|| ops::call::<ScaledAdd>(rows)).is_err());
    }

    /// The refusal names the operator: the grid would report that it has no block, which tells a
    /// caller nothing about the call.
    #[test]
    fn a_blend_of_no_elements_is_refused_by_name() {
        let empty = blend(view(DType::BF16, &[2, 0]), view(DType::F32, &[2, 0]));
        let error = crate::testing::meta(|| ops::call::<ScaledAdd>(empty)).unwrap_err();
        assert!(error.to_string().contains("scaled_add"), "{error}");
    }

    fn residual(scale: &[u64]) -> ScaledResidualArgs {
        ScaledResidualArgs {
            hidden: view(DType::BF16, &[2, 64]),
            update: view(DType::BF16, &[2, 64]),
            update_bias: None,
            scale: view(DType::BF16, scale),
        }
    }

    /// The residual's program reads one factor per channel, so a scale of any other width would
    /// be read past its end.
    #[test]
    fn a_residual_scale_is_a_whole_row() {
        crate::testing::meta(|| ops::call::<ScaledResidual>(residual(&[64]))).unwrap();
        for width in [1, 2, 63, 65] {
            assert!(
                crate::testing::meta(|| ops::call::<ScaledResidual>(residual(&[width]))).is_err(),
                "a scale of {width} elements is no row"
            );
        }
    }

    /// The normalizing programs read a scale of one element as the broadcast form a per-step
    /// table hands over, and a whole row as the per-channel form.
    #[test]
    fn a_normalizing_scale_is_one_factor_or_a_whole_row() {
        let normalized = |width: u64| ScaledResidualRmsNormArgs {
            hidden: view(DType::BF16, &[2, 64]),
            update: view(DType::BF16, &[2, 64]),
            update_bias: None,
            scale: view(DType::BF16, &[width]),
            weight: view(DType::BF16, &[64]),
            out: view(DType::BF16, &[2, 64]),
            eps: 1e-6,
            partials: None,
        };
        for width in [1, 64] {
            crate::testing::meta(|| ops::call::<ScaledResidualRmsNorm>(normalized(width))).unwrap();
        }
        for width in [2, 63, 65] {
            assert!(
                crate::testing::meta(|| ops::call::<ScaledResidualRmsNorm>(normalized(width)))
                    .is_err(),
                "a scale of {width} elements is neither one factor nor a row"
            );
        }
    }
}
