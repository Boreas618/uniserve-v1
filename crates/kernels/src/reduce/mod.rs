//! `reduce`'s kernel: one Triton program per group of outputs, its input read through its
//! strides ([`crate::strided`]).
//!
//! The kept axes and the reduced axes are two index spaces, each merged on its own: a reduction
//! along the last axis of a contiguous tensor keeps one axis and reduces one, whatever the
//! tensor's rank. A program reads `tile` elements of the reduction for each of `block / tile`
//! outputs at a time, so that a long reduction of few outputs and a short one of many both fill a
//! block. The tile is the reduction's class — the least power of two that holds its length —
//! capped at the block, so the lengths a model reduces over (a sequence that grows by a token)
//! share programs.

use ops::compute::{self, Arg, File, Source};
use ops::reduce::{Args, Function, Reduce};
use ops::{Error, Kernel, LaunchGrid, Operand, Registry, Result, abi};
use tensor::DType;

use crate::strided::{self, BLOCK, ELEMENTS, WARPS};

/// `reduce`'s Triton program.
const REDUCE: Source = Source::Triton {
    files: &[File {
        path: "reduce.py",
        text: include_str!("reduce.py"),
    }],
    module: "reduce",
    kernel: "_reduce_kernel",
};

pub(crate) fn register(registry: &mut Registry) {
    registry.kernel::<Reduce, _>(crate::PACKAGE, "", ReduceTriton);
}

/// `x` along the axes a reduction keeps and along the ones it reduces, each merged into the axes
/// a program traverses.
///
/// The first is the view of `x` at index zero of every reduced axis, whose elements the outputs
/// follow in row-major order; the second is the view at index zero of every kept axis, whose
/// elements one output folds.
fn split(x: &Operand, axes: &[usize]) -> (Operand, Operand) {
    let [kept] = strided::merge_axes([&strided::select_axes(x, |axis| !axes.contains(&axis))]);
    let [reduced] = strided::merge_axes([&strided::select_axes(x, |axis| axes.contains(&axis))]);
    (kept, reduced)
}

/// The elements of the reduction one program reads for each output at a time: the reduction's
/// class, the least power of two that holds `length`, capped at the block.
fn tile(length: u64) -> u64 {
    length.max(1).next_power_of_two().min(BLOCK)
}

/// The type a reduction over `dtype` elements accumulates in: FP32 for a half-precision or FP32
/// element, FP64 for FP64, 64 bits for an integer.
fn accumulate(dtype: DType) -> &'static str {
    match dtype {
        DType::F64 => "fp64",
        DType::F16 | DType::BF16 | DType::F32 => "fp32",
        _ => "i64",
    }
}

/// `reduce` on its Triton program.
struct ReduceTriton;

impl Kernel<Reduce> for ReduceTriton {
    fn launch(&self, args: Args<'_>) -> Result<()> {
        const NAME: &str = "reduce";

        let (dtype, function) = (args.x.dtype, args.function);
        strided::require_element(NAME, "dtype", dtype, &ELEMENTS)?;
        let rank = args.x.rank();
        if args.axes.is_empty() {
            return Err(Error::argument(
                NAME,
                "a reduction along no axis folds nothing".to_owned(),
            ));
        }
        for (position, &axis) in args.axes.iter().enumerate() {
            if axis >= rank || args.axes[..position].contains(&axis) {
                return Err(Error::argument(
                    NAME,
                    format!(
                        "the axes {:?} do not each name one axis of a rank-{rank} input",
                        args.axes
                    ),
                ));
            }
        }
        if function == Function::AbsMax && !dtype.is_float() {
            return Err(Error::argument(
                NAME,
                format!(
                    "a largest magnitude is taken of floating elements, not of {}",
                    abi::name(dtype)
                ),
            ));
        }
        if function.indexes() && args.axes.len() != 1 {
            return Err(Error::argument(
                NAME,
                format!(
                    "{function} returns an index along one axis, and the call names {:?}",
                    args.axes
                ),
            ));
        }

        // The shape of `x` with every reduced extent one.
        let folded: Vec<usize> = args
            .x
            .dims()
            .iter()
            .enumerate()
            .map(|(axis, &extent)| if args.axes.contains(&axis) { 1 } else { extent })
            .collect();
        let output = function.output(dtype);
        strided::require_dtype(NAME, "out", &args.out, output)?;
        strided::require_shape(NAME, "out", &args.out, &folded)?;
        strided::require_elements(NAME, "out", &args.out)?;
        strided::require_contiguous(NAME, "out", &args.out)?;
        strided::require_words(NAME, "x", &args.x)?;

        let (kept, reduced) = split(&args.x, args.axes);
        let length = reduced.numel();
        if length == 0 && function != Function::Sum {
            return Err(Error::argument(
                NAME,
                format!(
                    "{function} over the axes {:?} of {:?} has no element to return",
                    args.axes,
                    args.x.dims()
                ),
            ));
        }

        let tile = tile(length);
        let rows = BLOCK / tile;
        let mut constants = vec![
            ("x", strided::pointer(dtype)),
            ("out", strided::pointer(output)),
            ("FUNCTION", function.to_string().into()),
            ("ACCUMULATE", accumulate(dtype).into()),
            ("KEPT", strided::rank(NAME, &kept)?),
            ("REDUCED", strided::rank(NAME, &reduced)?),
            ("ROWS", rows.into()),
            ("TILE", tile.into()),
            ("PDL", false.into()),
            ("num_warps", WARPS.into()),
        ];
        constants.extend(strided::words(&[
            "outputs", "length", "k1", "k2", "k3", "k4", "k5", "ks0", "ks1", "ks2", "ks3", "ks4",
            "ks5", "r1", "r2", "r3", "r4", "r5", "rs0", "rs1", "rs2", "rs3", "rs4", "rs5",
        ]));
        let module = compute::module(&REDUCE, &constants)?;

        let outputs = kept.numel();
        let mut arguments = vec![
            Arg::Read(&args.x),
            Arg::Write(&args.out),
            Arg::I64(outputs as i64),
            Arg::I64(length as i64),
        ];
        arguments.extend(strided::extents(&kept));
        arguments.extend(strided::strides(&kept));
        arguments.extend(strided::extents(&reduced));
        arguments.extend(strided::strides(&reduced));
        // One program folds `rows` outputs.
        compute::launch(
            &module,
            LaunchGrid::covering(outputs, rows)?,
            &mut arguments,
        )
    }
}
