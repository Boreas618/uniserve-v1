//! The row normalizations' kernels: one Triton program per row.

use ops::compute::{self, Arg, File, Source};
use ops::norm::{AddRmsNorm, AddRmsNormArgs};
use ops::{Error, Kernel, LaunchGrid, Registry, Result};
use tensor::DType;

use crate::triton::{extent, pointer};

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

pub(crate) fn register(registry: &mut Registry) {
    registry.kernel::<AddRmsNorm, _>(crate::PACKAGE, "", AddRmsNormTriton);
}

/// The row tile one program loads: the whole row, rounded up to a power of two.
fn row_tile(columns: u64) -> u64 {
    columns.max(1).next_power_of_two()
}

/// The warps of a row program: eight once a row tile reaches 2048 elements, four below.
fn row_warps(tile: u64) -> i64 {
    if tile >= 2048 { 8 } else { 4 }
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
        let narrow = u32::try_from(columns)
            .map_err(|_| Error::argument(NAME, format!("{columns} columns exceed an i32 row")))?;

        // Every operand is a region's tensor or a weight, whose rows start on sixteen-byte
        // bounds; `columns` is aligned where it is a multiple of sixteen.
        let tile = row_tile(columns);
        let module = compute::module(
            &ADD_RMS_NORM,
            &[
                ("x_ptr", pointer(dtype, true)),
                ("r_ptr", pointer(dtype, true)),
                ("w_ptr", pointer(dtype, true)),
                ("y_ptr", pointer(dtype, true)),
                ("c_ptr", pointer(dtype, true)),
                ("columns", extent(columns)),
                ("eps", compute::Value::of("fp32")),
                ("BLOCK", tile.into()),
                ("PDL", false.into()),
                ("CENTRED", args.centred.into()),
                ("num_warps", row_warps(tile).into()),
            ],
        )?;
        debug_assert!(matches!(dtype, DType::BF16 | DType::F16 | DType::F32));

        compute::launch(
            &module,
            LaunchGrid::linear(args.x.rows())?,
            &mut [
                Arg::Read(&args.x),
                Arg::Read(&args.residual),
                Arg::Read(&args.weight),
                Arg::Write(&args.out),
                Arg::Write(&args.residual_out),
                Arg::U32(narrow),
                Arg::F32(args.eps),
            ],
        )
    }
}
