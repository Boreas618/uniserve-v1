//! `transpose`'s kernel: the tiled transpose, one Triton program per `TILE × TILE` tile moved
//! through shared memory.

use ops::compute::{self, Arg, File, Source, Value};
use ops::transpose::{Args, Transpose};
use ops::{Error, Kernel, LaunchGrid, Operand, Registry, Result, abi};
use tensor::DType;

use crate::triton::pointer;

/// `transpose`'s Triton program.
const TRANSPOSE: Source = Source::Triton {
    files: &[File {
        path: "transpose.py",
        text: include_str!("transpose.py"),
    }],
    module: "transpose",
    kernel: "_transpose_kernel",
};

pub(crate) fn register(registry: &mut Registry) {
    registry.kernel::<Transpose, _>(crate::PACKAGE, "", TransposeTriton);
}

/// One side of the square tile a program moves through shared memory.
const TILE: u64 = 32;

/// The warps of a program over a [`TILE`]-sided tile.
const WARPS: i64 = 4;

/// The name of the operator.
const NAME: &str = "transpose";

/// Whether a view is packed: each axis's stride is the product of the extents after it.
///
/// A unit axis may carry any stride — a `[1, columns]` row taken from a taller matrix does, and it
/// still moves as one contiguous run — so the comparison is axis by axis rather than against a
/// row-major stride vector. Two axes that share an element are not packed and are refused by the
/// same test, because the stride of the outer one is then too small.
fn contiguous(view: &Operand) -> bool {
    let mut expected = 1;
    for axis in (0..view.rank()).rev() {
        let extent = view.dim(axis);
        if extent != 1 && view.stride(axis) != expected {
            return false;
        }
        expected *= extent;
    }
    true
}

/// Check that a view is a nonempty contiguous matrix of `dtype`, and return its extents.
fn matrix(view: &Operand, name: &str, dtype: DType) -> Result<(u64, u64)> {
    view.require_rank(NAME, 2)?;
    if view.dtype != dtype {
        return Err(Error::argument(
            NAME,
            format!(
                "expected {} {name}, found {}",
                abi::name(dtype),
                abi::name(view.dtype)
            ),
        ));
    }
    if !contiguous(view) {
        return Err(Error::argument(
            NAME,
            format!(
                "the {name} must be contiguous: its strides are {:?} over {:?}, which is not a \
                 packed layout",
                view.strides(),
                view.dims()
            ),
        ));
    }
    let (rows, columns) = (view.dim(0), view.dim(1));
    if rows == 0 || columns == 0 {
        return Err(Error::argument(
            NAME,
            format!("a {rows} × {columns} matrix has nothing to move"),
        ));
    }
    Ok((rows, columns))
}

/// `transpose` on its Triton program.
struct TransposeTriton;

impl Kernel<Transpose> for TransposeTriton {
    fn launch(&self, args: Args) -> Result<()> {
        // A layout operator moves the bits it was given, and nothing that would want an integer or
        // a narrow float transposes: the program has the three floating paths alone.
        let dtype = args.input.dtype;
        if !matches!(dtype, DType::F32 | DType::BF16 | DType::F16) {
            return Err(Error::argument(
                NAME,
                format!(
                    "expected f32, bf16 or f16 elements, found {}",
                    abi::name(dtype)
                ),
            ));
        }
        let (rows, columns) = matrix(&args.input, "input", dtype)?;
        let (out_rows, out_columns) = matrix(&args.out, "out", dtype)?;
        if (out_rows, out_columns) != (columns, rows) {
            return Err(Error::argument(
                NAME,
                format!(
                    "a {rows} × {columns} input needs a {columns} × {rows} output, the view is \
                     {out_rows} × {out_columns}"
                ),
            ));
        }

        let module = compute::module(
            &TRANSPOSE,
            &[
                ("input", pointer(dtype, true)),
                ("out", pointer(dtype, true)),
                ("rows", Value::of("i64")),
                ("columns", Value::of("i64")),
                ("block", Value::of("i32")),
                ("BLOCK", TILE.into()),
                ("PDL", false.into()),
                ("num_warps", WARPS.into()),
            ],
        )?;

        // One program per tile: the source is read a tile of columns at a time and the destination
        // is written a tile of rows at a time, so the grid is the tile grid.
        compute::launch(
            &module,
            LaunchGrid::new([columns.div_ceil(TILE), rows.div_ceil(TILE), 1])?,
            &mut [
                Arg::Read(&args.input),
                Arg::Write(&args.out),
                Arg::I64(rows as i64),
                Arg::I64(columns as i64),
                Arg::I32(TILE as i32),
            ],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn view(dtype: DType, shape: &[u64], strides: &[u64]) -> Operand {
        Operand::with_strides(
            platform::DevicePtr::from_address(0x1000),
            dtype,
            shape,
            strides,
        )
    }

    /// The refusal of a call of `input` into `out`.
    fn refusal(input: Operand, out: Operand) -> String {
        crate::testing::meta(|| ops::call::<Transpose>(Args { input, out }))
            .unwrap_err()
            .to_string()
    }

    #[test]
    fn a_contiguous_matrix_is_moved_into_its_transpose() {
        let input = view(DType::F32, &[4, 8], &[8, 1]);
        let out = view(DType::F32, &[8, 4], &[4, 1]);
        crate::testing::meta(|| ops::call::<Transpose>(Args { input, out })).unwrap();
    }

    #[test]
    fn a_strided_side_is_refused_with_its_strides_in_the_message() {
        // A transposed view of the same storage: it looks like the result but every element is in
        // the wrong place, which is exactly the call this operator exists to replace.
        let input = view(DType::F32, &[4, 8], &[8, 1]);
        let message = refusal(input, view(DType::F32, &[8, 4], &[1, 8]));
        assert!(message.contains("must be contiguous"), "{message}");

        let message = refusal(
            view(DType::F32, &[4, 8], &[16, 1]),
            view(DType::F32, &[8, 4], &[4, 1]),
        );
        assert!(message.contains("[16, 1]"), "{message}");
    }

    #[test]
    fn a_single_row_is_packed_whatever_stride_the_view_carries() {
        // One frame's channels taken from a taller matrix: the row moves as one run, so refusing it
        // would refuse a one-frame clip.
        let one_row = view(DType::F32, &[1, 8], &[999, 1]);
        let out = view(DType::F32, &[8, 1], &[1, 1]);
        crate::testing::meta(|| {
            ops::call::<Transpose>(Args {
                input: one_row,
                out,
            })
        })
        .unwrap();
        assert!(!contiguous(&view(DType::F32, &[2, 8], &[4, 1])));
    }

    #[test]
    fn only_nonempty_matrices_of_one_floating_type_are_transposed() {
        let message = refusal(
            view(DType::F32, &[4, 8], &[8, 1]),
            view(DType::BF16, &[8, 4], &[4, 1]),
        );
        assert!(message.contains("expected f32 out"), "{message}");

        let message = refusal(view(DType::F32, &[8], &[1]), view(DType::F32, &[8], &[1]));
        assert!(message.contains("expected 2 axes"), "{message}");

        let message = refusal(
            view(DType::F32, &[0, 8], &[8, 1]),
            view(DType::F32, &[8, 0], &[1, 1]),
        );
        assert!(message.contains("nothing to move"), "{message}");

        let message = refusal(
            view(DType::I32, &[4, 8], &[8, 1]),
            view(DType::I32, &[8, 4], &[4, 1]),
        );
        assert!(message.contains("expected f32, bf16 or f16"), "{message}");
    }
}
