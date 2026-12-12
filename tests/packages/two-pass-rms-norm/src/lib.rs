//! `rms_norm` as a CUDA kernel that reads a row in two passes (`two_pass_rms_norm.cu`), its
//! outputs the built-in kernel's bit for bit.
//!
//! The built-in kernel of a BF16 row holds the row in its threads' registers, sums the row's
//! squares with warp shuffles, and starts before the kernel launched before it has ended. This
//! one is launched as an ordinary grid, sums the squares into shared memory in a first pass and
//! reads the row again to scale it, in blocks of `threads` threads: the package's parameter,
//! which the deployment states in its `register` call. It performs the built-in kernel's
//! floating-point operations on the same operands in the same order, whatever the thread count
//! (the kernel's source states the correspondence), so a deployment that registers it computes
//! every `rms_norm` call of its model with another kernel and to the same bits: an update to it
//! is a kernel generation whose comparison with the serving generation measures no difference,
//! in any parallel layout and for any batch.
//!
//! A row the built-in kernel does not compute with its BF16 kernel (elements of another type, a
//! weight of several rows, more than 8192 columns) launches the built-in package's whole-row
//! program, compiled with the built-in kernel's constants: the same module the built-in kernel
//! launches for it.

use hlse::compute::{self, Arg, Constant, File, Grid, Source, Value};
use hlse::kernel::Kernel;
use hlse::tensor::{DType, Tensor};
use hlse::{Error, Result, register};
use layers::ops::{RmsNorm, RmsNormArgs};

/// The two-pass kernel's source: the unit `two_pass_rms_norm.cu`, compiled by its build module.
const TWO_PASS_SOURCE: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("two_pass_rms_norm.cu", "two_pass_rms_norm.cu"),
        hlse::kernel_file!("two_pass_rms_norm_build.py", "two_pass_rms_norm_build.py"),
    ],
    module: "two_pass_rms_norm_build",
};

/// The built-in package's whole-row program, the Triton function `_rms_norm_kernel` of its
/// module `rms_norm`.
const WHOLE_ROW_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "rms_norm.py",
        package: "builtin-kernels",
        file: "element/norm/rms_norm.py",
    }],
    module: "rms_norm",
    kernel: "_rms_norm_kernel",
};

/// The columns of the widest row the two-pass kernel computes, as of the built-in BF16 kernel:
/// four 8-element vectors for each of 256 partial sums.
const WIDEST: usize = 8192;

/// `rms_norm`, one block a row, the row read in two passes.
pub struct TwoPassRmsNorm {
    /// The threads of a block: a power of two from 32 to 256, whole warps that divide the 256
    /// partial sums of a row among them.
    pub threads: usize,
}

/// Registers [`TwoPassRmsNorm`] for every call of `rms_norm`, in blocks of `threads` threads.
///
/// # Panics
///
/// A thread count that is not a power of two from 32 to 256.
pub fn register(threads: usize) {
    assert!(
        threads.is_power_of_two() && (32..=256).contains(&threads),
        "rms_norm sums a row's 256 partial sums in blocks of 32, 64, 128 or 256 threads, not \
         {threads}"
    );
    register::kernel::<RmsNorm>("", TwoPassRmsNorm { threads });
}

impl Kernel<RmsNorm> for TwoPassRmsNorm {
    fn launch(&self, arguments: RmsNormArgs<'_>) -> Result<()> {
        let RmsNormArgs {
            x,
            weight,
            eps,
            centred,
            out,
        } = arguments;

        let shape = x.shape();
        let columns = shape.last().copied().unwrap_or(0);
        let rows = shape
            .split_last()
            .map_or(1, |(_, leading)| leading.iter().product::<usize>());
        if rows == 0 || columns == 0 {
            return Ok(());
        }

        // A weight of several rows scales row `i` by its row `i mod groups`.
        let gain = weight.shape().iter().product::<usize>();
        let groups = gain.checked_div(columns).unwrap_or(1).max(1);

        // The rows the built-in kernel computes with its BF16 kernel, on the devices it launches
        // that kernel on; every other row takes the whole-row program, as there.
        let bf16 = [x, weight, &*out]
            .iter()
            .all(|tensor| tensor.dtype() == DType::Bf16 && row_major(tensor));
        let blackwell =
            compute::properties().is_ok_and(|properties| properties.capability >= (9, 0));
        if !(groups == 1 && columns <= WIDEST && columns.is_multiple_of(8) && bf16 && blackwell) {
            return whole_row(x, weight, eps, centred, out, (rows, columns, groups));
        }

        let module = compute::module(TWO_PASS_SOURCE, &[("THREADS", Value::from(self.threads))])?;

        compute::launch(
            &module,
            Grid::linear(rows),
            &mut [
                Arg::Read(x),
                Arg::Read(weight),
                Arg::Write(out),
                Arg::from(columns as i32),
                Arg::from(eps),
                Arg::from(i32::from(centred)),
            ],
        )
    }
}

/// Launches the built-in package's whole-row program over `rows` rows of `columns` columns, the
/// weight of `groups` rows, with the constants the built-in kernel compiles it with: the row's
/// tile is the row rounded up to a power of two, in eight warps from 2048 elements up and four
/// below.
fn whole_row(
    x: &Tensor,
    weight: &Tensor,
    eps: f32,
    centred: bool,
    out: &mut Tensor,
    (rows, columns, groups): (usize, usize, usize),
) -> Result<()> {
    let tile = columns.next_power_of_two();
    let constants: [Constant; 10] = [
        ("x_ptr", pointer(x.dtype())?),
        ("w_ptr", pointer(weight.dtype())?),
        ("y_ptr", pointer(out.dtype())?),
        (
            "columns",
            Value::Type {
                name: "i32",
                aligned: columns.is_multiple_of(16),
            },
        ),
        (
            "eps",
            Value::Type {
                name: "fp32",
                aligned: false,
            },
        ),
        ("BLOCK", Value::from(tile)),
        ("PDL", Value::Bool(true)),
        ("CENTRED", Value::Bool(centred)),
        ("GROUPS", Value::from(groups)),
        (
            "num_warps",
            Value::Integer(if tile >= 2048 { 8 } else { 4 }),
        ),
    ];
    let module = compute::module(WHOLE_ROW_SOURCE, &constants)?;

    compute::launch(
        &module,
        Grid::linear(rows),
        &mut [
            Arg::Read(x),
            Arg::Read(weight),
            Arg::Write(out),
            Arg::from(columns),
            Arg::from(eps),
        ],
    )
}

/// Whether `tensor`'s elements follow each other in row-major order, as the built-in kernel
/// states it: an axis of one element is never stepped over, so it may carry any stride.
fn row_major(tensor: &Tensor) -> bool {
    let (shape, strides) = (tensor.shape(), tensor.strides());
    let mut expected = 1;
    for (&extent, &stride) in shape.iter().zip(&strides).rev() {
        if extent != 1 && stride != expected {
            return false;
        }
        expected *= extent;
    }
    shape.len() == strides.len()
}

/// Triton's name of a pointer to elements of `dtype`, aligned: every operand is a tensor the
/// base allocated or a weight, whose rows start on sixteen-byte bounds.
fn pointer(dtype: DType) -> Result<Value> {
    let name = match dtype {
        DType::Bf16 => "*bf16",
        DType::F16 => "*fp16",
        DType::F32 => "*fp32",
        other => {
            return Err(Error::new(format!(
                "rms_norm computes no {} rows",
                other.name()
            )));
        }
    };
    Ok(Value::Type {
        name,
        aligned: true,
    })
}
