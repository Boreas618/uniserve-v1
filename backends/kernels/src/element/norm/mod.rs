//! The row normalizations' kernels: one Triton program per row.
//!
//! Each program loads its whole row (the softmax reads its row in chunks), so its tile is the row
//! rounded up to a power of two and its warps follow the tile. The row count is the grid's and
//! the row width a launch argument; the element types, the tile and the variant a call asks for
//! are the module's constants.

use ops::compute::{self, Arg, File, Source, Value};
use ops::norm::{
    AddRmsNorm, AddRmsNormArgs, GatedRmsNorm, GatedRmsNormArgs, LayerNorm, LayerNormArgs, RmsNorm,
    RmsNormArgs, Softmax, SoftmaxArgs,
};
use ops::{Error, Kernel, LaunchGrid, Operand, Registry, Result};

use crate::triton::{extent, pointer, row_tile};

/// `add_rms_norm`'s Triton program: one program adds a residual row, keeps the FP32 sum,
/// normalizes it and rounds once into each output.
const ADD_RMS_NORM: Source = Source::Triton {
    files: &[File {
        path: "add_rms_norm.py",
        text: include_str!("add_rms_norm.py"),
    }],
    module: "add_rms_norm",
    kernel: "_add_rms_norm_kernel",
};

/// `rms_norm`'s Triton program: one program normalizes a row by its FP32 RMS and a gain row.
const RMS_NORM: Source = Source::Triton {
    files: &[File {
        path: "rms_norm.py",
        text: include_str!("rms_norm.py"),
    }],
    module: "rms_norm",
    kernel: "_rms_norm_kernel",
};

/// `gated_rms_norm`'s Triton program: one program normalizes a row and gates it.
const GATED_RMS_NORM: Source = Source::Triton {
    files: &[File {
        path: "gated_rms_norm.py",
        text: include_str!("gated_rms_norm.py"),
    }],
    module: "gated_rms_norm",
    kernel: "_gated_rms_norm_kernel",
};

/// `layer_norm`'s Triton program: one program centres and scales a row.
const LAYER_NORM: Source = Source::Triton {
    files: &[File {
        path: "layer_norm.py",
        text: include_str!("layer_norm.py"),
    }],
    module: "layer_norm",
    kernel: "_layer_norm_kernel",
};

/// `softmax`'s Triton program: one program reads its row in chunks of [`SOFTMAX_TILE`] columns.
const SOFTMAX: Source = Source::Triton {
    files: &[File {
        path: "softmax.py",
        text: include_str!("softmax.py"),
    }],
    module: "softmax",
    kernel: "_softmax_kernel",
};

/// Columns one `softmax` program reads at a time: a chunk of the row, so a row may be a whole
/// vocabulary.
const SOFTMAX_TILE: u64 = 8192;

pub(crate) fn register(registry: &mut Registry) {
    registry.kernel::<AddRmsNorm, _>(crate::PACKAGE, "", AddRmsNormTriton);
    registry.kernel::<RmsNorm, _>(crate::PACKAGE, "", RmsNormTriton);
    registry.kernel::<GatedRmsNorm, _>(crate::PACKAGE, "", GatedRmsNormTriton);
    registry.kernel::<LayerNorm, _>(crate::PACKAGE, "", LayerNormTriton);
    registry.kernel::<Softmax, _>(crate::PACKAGE, "", SoftmaxTriton);
}

/// The warps of a row program: eight once a row tile reaches 2048 elements, four below.
fn row_warps(tile: u64) -> i64 {
    if tile >= 2048 { 8 } else { 4 }
}

/// `columns` as the `i32` row width a row program takes.
fn row_width(operator: &'static str, columns: u64) -> Result<u32> {
    u32::try_from(columns)
        .ok()
        .filter(|width| i32::try_from(*width).is_ok())
        .ok_or_else(|| Error::argument(operator, format!("{columns} columns exceed an i32 row")))
}

/// Refuses `view` unless it holds as many rows as `x`.
fn same_rows(operator: &'static str, name: &str, view: &Operand, x: &Operand) -> Result<()> {
    if view.rows() != x.rows() {
        return Err(Error::argument(
            operator,
            format!("{} input rows but {} {name} rows", x.rows(), view.rows()),
        ));
    }
    Ok(())
}

/// `add_rms_norm` on its Triton program.
struct AddRmsNormTriton;

impl Kernel<AddRmsNorm> for AddRmsNormTriton {
    fn launch(&self, args: AddRmsNormArgs) -> Result<()> {
        const NAME: &str = "add_rms_norm";

        let dtype = args.x.dtype;
        let columns = args.x.last();
        args.residual.require_row(NAME, dtype, columns)?;
        args.out.require_row(NAME, dtype, columns)?;
        args.residual_out.require_row(NAME, dtype, columns)?;
        args.x.require_row(NAME, dtype, columns)?;
        if args.residual.rows() != args.x.rows() || args.out.rows() != args.x.rows() {
            return Err(Error::argument(
                NAME,
                format!(
                    "{} input rows, {} residual rows, {} output rows",
                    args.x.rows(),
                    args.residual.rows(),
                    args.out.rows()
                ),
            ));
        }
        args.weight.require_shape(NAME, &[columns])?;
        let width = row_width(NAME, columns)?;

        // Every operand is a region's tensor or a weight, whose rows start on sixteen-byte
        // bounds; `columns` is aligned where it is a multiple of sixteen. The weight is read in
        // its own element type and widened to FP32.
        let tile = row_tile(columns);
        let module = compute::module(
            &ADD_RMS_NORM,
            &[
                ("x_ptr", pointer(dtype, true)),
                ("r_ptr", pointer(dtype, true)),
                ("w_ptr", pointer(args.weight.dtype, true)),
                ("y_ptr", pointer(dtype, true)),
                ("c_ptr", pointer(dtype, true)),
                ("columns", extent(columns)),
                ("eps", Value::of("fp32")),
                ("BLOCK", tile.into()),
                ("PDL", false.into()),
                ("CENTRED", args.centred.into()),
                ("num_warps", row_warps(tile).into()),
            ],
        )?;

        compute::launch(
            &module,
            LaunchGrid::linear(args.x.rows())?,
            &mut [
                Arg::Read(&args.x),
                Arg::Read(&args.residual),
                Arg::Read(&args.weight),
                Arg::Write(&args.out),
                Arg::Write(&args.residual_out),
                Arg::U32(width),
                Arg::F32(args.eps),
            ],
        )
    }
}

/// `rms_norm` on its Triton program.
struct RmsNormTriton;

impl Kernel<RmsNorm> for RmsNormTriton {
    fn launch(&self, args: RmsNormArgs) -> Result<()> {
        const NAME: &str = "rms_norm";

        let dtype = args.x.dtype;
        let columns = args.x.last();
        args.x.require_row(NAME, dtype, columns)?;
        args.out.require_row(NAME, dtype, columns)?;
        same_rows(NAME, "output", &args.out, &args.x)?;

        // The gain is `groups` rows of the row width, and the rows are whole groups: a program
        // reads gain row `row mod groups`, which the module compiles in.
        args.weight.require_rank(NAME, 1)?;
        let gain = args.weight.numel();
        let groups = gain.checked_div(columns).unwrap_or(0);
        if groups == 0 || gain != groups * columns || !args.x.rows().is_multiple_of(groups) {
            return Err(Error::argument(
                NAME,
                format!(
                    "{} rows under a gain of {gain} elements: the gain is whole rows of \
                     {columns} whose count divides the rows",
                    args.x.rows()
                ),
            ));
        }
        let width = row_width(NAME, columns)?;

        let tile = row_tile(columns);
        let module = compute::module(
            &RMS_NORM,
            &[
                ("x_ptr", pointer(dtype, true)),
                ("w_ptr", pointer(args.weight.dtype, true)),
                ("y_ptr", pointer(dtype, true)),
                ("columns", extent(columns)),
                ("eps", Value::of("fp32")),
                ("BLOCK", tile.into()),
                ("PDL", false.into()),
                ("CENTRED", args.centred.into()),
                ("GROUPS", groups.into()),
                ("num_warps", row_warps(tile).into()),
            ],
        )?;

        compute::launch(
            &module,
            LaunchGrid::linear(args.x.rows())?,
            &mut [
                Arg::Read(&args.x),
                Arg::Read(&args.weight),
                Arg::Write(&args.out),
                Arg::U32(width),
                Arg::F32(args.eps),
            ],
        )
    }
}

/// `gated_rms_norm` on its Triton program.
struct GatedRmsNormTriton;

impl Kernel<GatedRmsNorm> for GatedRmsNormTriton {
    fn launch(&self, args: GatedRmsNormArgs) -> Result<()> {
        const NAME: &str = "gated_rms_norm";

        let dtype = args.x.dtype;
        let columns = args.x.last();
        if columns == 0 {
            return Err(Error::argument(NAME, "a row of no elements has no RMS"));
        }
        for (name, view) in [("x", &args.x), ("out", &args.out)] {
            view.require_row(NAME, dtype, columns)
                .map_err(|error| Error::argument(NAME, format!("{name}: {error}")))?;
            if !view.is_row_major() {
                return Err(Error::argument(
                    NAME,
                    format!("the {name} rows are not contiguous"),
                ));
            }
            same_rows(NAME, name, view, &args.x)?;
        }
        // `gate` may match `x` directly (contiguous `[rows, columns]`) or be a strided
        // `[tokens, heads * columns]` slice from a fused projection paired with 3D
        // `[tokens, heads, columns]` `x`/`out`.
        let (heads, gate_token_stride, gate_aligned) = if args.x.rank() == 3
            && args.gate.rank() == 2
            && args.gate.dim(0) == args.x.dim(0)
            && args.gate.dim(1) == args.x.dim(1) * columns
        {
            args.gate
                .require_row(NAME, dtype, args.gate.dim(1))
                .map_err(|error| Error::argument(NAME, format!("gate: {error}")))?;
            (args.x.dim(1), args.gate.stride(0), false)
        } else {
            args.gate
                .require_row(NAME, dtype, columns)
                .map_err(|error| Error::argument(NAME, format!("gate: {error}")))?;
            if !args.gate.is_row_major() {
                return Err(Error::argument(
                    NAME,
                    "the gate rows are not contiguous".to_owned(),
                ));
            }
            same_rows(NAME, "gate", &args.gate, &args.x)?;
            (1, columns, true)
        };
        args.weight.require_shape(NAME, &[columns])?;
        args.weight.require_row(NAME, dtype, columns)?;
        let width = row_width(NAME, columns)?;
        let heads_word = row_width(NAME, heads)?;

        let tile = row_tile(columns);
        let module = compute::module(
            &GATED_RMS_NORM,
            &[
                ("x_ptr", pointer(dtype, true)),
                ("gate_ptr", pointer(dtype, gate_aligned)),
                ("w_ptr", pointer(dtype, true)),
                ("y_ptr", pointer(dtype, true)),
                ("columns", extent(columns)),
                ("heads", Value::of("u32")),
                ("gate_token_stride", Value::of("i64")),
                ("eps", Value::of("fp32")),
                ("BLOCK", tile.into()),
                ("SIGMOID", args.sigmoid.into()),
                ("num_warps", row_warps(tile).into()),
            ],
        )?;

        compute::launch(
            &module,
            LaunchGrid::linear(args.x.rows())?,
            &mut [
                Arg::Read(&args.x),
                Arg::Read(&args.gate),
                Arg::Read(&args.weight),
                Arg::Write(&args.out),
                Arg::U32(width),
                Arg::U32(heads_word),
                Arg::I64(gate_token_stride as i64),
                Arg::F32(args.eps),
            ],
        )
    }
}

/// `layer_norm` on its Triton program.
struct LayerNormTriton;

impl Kernel<LayerNorm> for LayerNormTriton {
    fn launch(&self, args: LayerNormArgs) -> Result<()> {
        const NAME: &str = "layer_norm";

        let dtype = args.x.dtype;
        let columns = args.x.last();
        args.x.require_row(NAME, dtype, columns)?;
        args.out.require_row(NAME, dtype, columns)?;
        same_rows(NAME, "output", &args.out, &args.x)?;
        args.weight.require_shape(NAME, &[columns])?;
        if let Some(bias) = &args.bias {
            bias.require_shape(NAME, &[columns])?;
        }
        let width = row_width(NAME, columns)?;

        // Without a bias the bias slot holds the weight's address, which the program never reads
        // under a false bias flag. The row width is a launch word and no constant of the module.
        let bias = args.bias.as_ref().unwrap_or(&args.weight);
        let tile = row_tile(columns);
        let module = compute::module(
            &LAYER_NORM,
            &[
                ("x_ptr", pointer(dtype, false)),
                ("weight_ptr", pointer(args.weight.dtype, false)),
                ("bias_ptr", pointer(bias.dtype, false)),
                ("out_ptr", pointer(dtype, false)),
                ("columns", Value::of("i32")),
                ("eps", Value::of("fp32")),
                ("has_bias", Value::of("i32")),
                ("BLOCK", tile.into()),
                ("HAS_BIAS", args.bias.is_some().into()),
                ("PDL", false.into()),
                ("num_warps", row_warps(tile).into()),
            ],
        )?;

        compute::launch(
            &module,
            LaunchGrid::linear(args.x.rows())?,
            &mut [
                Arg::Read(&args.x),
                Arg::Read(&args.weight),
                Arg::Read(bias),
                Arg::Write(&args.out),
                Arg::U32(width),
                Arg::F32(args.eps),
                Arg::I32(i32::from(args.bias.is_some())),
            ],
        )
    }
}

/// `softmax` on its Triton program.
struct SoftmaxTriton;

impl Kernel<Softmax> for SoftmaxTriton {
    fn launch(&self, args: SoftmaxArgs) -> Result<()> {
        const NAME: &str = "softmax";

        let dtype = args.x.dtype;
        let columns = args.x.last();
        args.x.require_row(NAME, dtype, columns)?;
        args.out.require_row(NAME, dtype, columns)?;
        same_rows(NAME, "output", &args.out, &args.x)?;
        let width = row_width(NAME, columns)?;

        let module = compute::module(
            &SOFTMAX,
            &[
                ("x_ptr", pointer(dtype, false)),
                ("out_ptr", pointer(dtype, false)),
                ("columns", Value::of("i32")),
                ("BLOCK", SOFTMAX_TILE.into()),
                ("PDL", false.into()),
                ("num_warps", row_warps(SOFTMAX_TILE).into()),
            ],
        )?;

        compute::launch(
            &module,
            LaunchGrid::linear(args.x.rows())?,
            &mut [Arg::Read(&args.x), Arg::Write(&args.out), Arg::U32(width)],
        )
    }
}
