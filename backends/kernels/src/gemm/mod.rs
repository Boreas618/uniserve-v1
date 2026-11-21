//! The kernel of `ops::gemm`: one dense product through cuBLASLt, a native module.
//!
//! cuBLASLt's algorithm choice, its workspace and its epilogue are the module's host code
//! (`gemm.cpp`), so the grid is the library's and the launch computes none. The module is compiled
//! for the element types, the weight order and whether a bias is added; every extent and stride
//! is a value of the call ([`Call`]), whose C declaration is generated into `uniserve_gemm.h`.
//!
//! Each operand is a matrix of rows: its last axis is contiguous, its rows are one fixed stride
//! apart, and that stride is no shorter than a row. The library reads the row stride as a leading
//! dimension, so a window of a wider tensor is read in place, while a transposed, a stepped and a
//! broadcast view are refused; their caller makes them contiguous first.

use std::ffi::{c_char, c_void};

use ops::abi::{self, MESSAGE};
use ops::compute::{self, Arg, File, Source};
use ops::gemm::{Args, Gemm, WeightOrder};
use ops::{Error, Kernel, LaunchGrid, NativeCall, Op, Operand, Registry, Result};
use tensor::DType;

/// `gemm`'s cuBLASLt module: its host code and the build module that compiles it.
const CUBLAS_LT: Source = Source::Cuda {
    files: &[
        File {
            path: "build.py",
            text: include_str!("../../../../packages/kernels/builtin-kernels/kernels/linear/gemm/build.py"),
        },
        File {
            path: "gemm.cpp",
            text: include_str!("../../../../packages/kernels/builtin-kernels/kernels/linear/gemm/gemm.cpp"),
        },
        File {
            path: "gemm.h",
            text: include_str!("../../../../packages/kernels/builtin-kernels/kernels/linear/gemm/gemm.h"),
        },
    ],
    module: "build",
};

pub(crate) fn register(registry: &mut Registry) {
    registry.kernel::<Gemm, _>(crate::PACKAGE, "", CublasLt);
}

/// The call structure the module's entry receives, declared to it as `UniserveGemmCall`
/// (`uniserve_gemm.h`, generated with its layout asserted: `headers`).
#[repr(C)]
#[derive(abi::Layout)]
pub(crate) struct Call {
    /// `[m, n]` row-major, the product.
    pub(crate) out: *mut c_void,
    /// `[m, k]` row-major, the activations.
    pub(crate) input: *const c_void,
    /// The weight in the call's order: `[k, n]` (kxn) or `[n, k]` (nxk).
    pub(crate) weight: *const c_void,
    /// `[n]` when the epilogue adds a bias, null otherwise.
    pub(crate) bias: *const c_void,
    /// `[1]` F32 weight scale for FP8, null for 16-bit or 32-bit weights.
    pub(crate) weight_scale: *const f32,
    /// `[1]` F32 input scale for FP8, null for 16-bit or 32-bit inputs.
    pub(crate) input_scale: *const f32,
    /// Rows of the input and of the product.
    pub(crate) m: i64,
    /// Columns of the product.
    pub(crate) n: i64,
    /// The contraction length.
    pub(crate) k: i64,
    /// Elements between consecutive input rows.
    pub(crate) input_row_stride: i64,
    /// Elements between consecutive weight rows of the stored order.
    pub(crate) weight_row_stride: i64,
    /// Elements between consecutive output rows.
    pub(crate) out_row_stride: i64,
    /// A scalar applied to the product before the epilogue; 1.0 for a plain product.
    pub(crate) alpha: f32,
    /// The entry's message on a nonzero return.
    pub(crate) error: [c_char; MESSAGE],
}

impl NativeCall for Call {
    fn message(&self) -> Option<&str> {
        abi::message(&self.error)
    }
}

/// `gemm` on cuBLASLt.
struct CublasLt;

/// The extents of one product: `m` rows, `n` columns, a contraction of `k`, and the weight's
/// row stride in its stored order.
struct Shape {
    m: u64,
    n: u64,
    k: u64,
    weight_row_stride: u64,
}

/// cuBLASLt's data type of an operand's elements.
fn data_type(dtype: DType) -> Result<&'static str> {
    match dtype {
        DType::BF16 => Ok("CUDA_R_16BF"),
        DType::F16 => Ok("CUDA_R_16F"),
        DType::F32 => Ok("CUDA_R_32F"),
        other => Err(Error::argument(
            Gemm::NAME,
            format!(
                "{} operands; the product reads bf16, f16 or f32",
                abi::name(other)
            ),
        )),
    }
}

/// Refuses arguments the module cannot compute: every rule a call's views must meet, with the
/// product's extents when they do.
fn check(args: &Args) -> Result<Shape> {
    // A contraction is one type on both sides: `cublasLtMatmul` takes a single compute type, and a
    // pair of different operand types is no module of this kernel.
    if args.input.dtype != args.weight.dtype {
        return Err(Error::argument(
            Gemm::NAME,
            format!(
                "the operands are {} input against {} weight: a contraction takes one type on both sides",
                abi::name(args.input.dtype),
                abi::name(args.weight.dtype)
            ),
        ));
    }
    data_type(args.input.dtype)?;
    data_type(args.out.dtype)?;

    let m = args.input.rows();
    let k = args.input.last();
    let n = match args.order {
        WeightOrder::KxN => args.weight.last(),
        WeightOrder::NxK => args.weight.rows(),
    };
    args.input.require_row(Gemm::NAME, args.input.dtype, k)?;
    args.out.require_shape(Gemm::NAME, &[m, n])?;
    if args.out.last_stride() != 1 {
        return Err(Error::argument(
            Gemm::NAME,
            format!(
                "expected a unit stride on the output's last axis, found {}",
                args.out.last_stride()
            ),
        ));
    }
    let weight_dims = match args.order {
        WeightOrder::KxN => [k, n],
        WeightOrder::NxK => [n, k],
    };
    args.weight.require_shape(Gemm::NAME, &weight_dims)?;
    if args.weight.last_stride() != 1 {
        return Err(Error::argument(
            Gemm::NAME,
            format!(
                "expected a unit stride on the weight's last axis, found {}: a transposed weight \
                 is the other weight order over the stored matrix",
                args.weight.last_stride()
            ),
        ));
    }
    require_rows("input", &args.input)?;
    require_rows("weight", &args.weight)?;
    require_rows("out", &args.out)?;
    if let Some(bias) = &args.bias {
        bias.require_shape(Gemm::NAME, &[n])?;
    }

    // The call structure carries every extent and stride as an `i64`.
    for value in [
        m,
        n,
        k,
        row_stride(&args.input),
        row_stride(&args.weight),
        row_stride(&args.out),
    ] {
        i64::try_from(value)
            .map_err(|_| Error::argument(Gemm::NAME, "an extent above i64::MAX"))?;
    }
    Ok(Shape {
        m,
        n,
        k,
        weight_row_stride: row_stride(&args.weight),
    })
}

/// Check that the rows of the operand `name` are what the entry reads: runs of its last axis,
/// one fixed stride apart, the stride no shorter than a run.
///
/// The entry receives a row count, a row length and one row stride, which its library takes as
/// a leading dimension. Rows closer than their length overlap, and a row repeated by a zero
/// stride is one address stated many times: neither is a matrix the library accepts. The axes
/// before the row axis only multiply the row count, so each of them steps over the rows inside
/// it.
fn require_rows(name: &str, operand: &Operand) -> Result<()> {
    let (stride, length) = (row_stride(operand), operand.last());
    if stride < length {
        return Err(Error::argument(
            Gemm::NAME,
            format!(
                "the {name}'s rows are {stride} elements apart and {length} long: a row stride \
                 is a leading dimension, which is no shorter than a row, in the view {:?} with \
                 strides {:?}",
                operand.dims(),
                operand.strides()
            ),
        ));
    }

    let rank = operand.rank();
    for axis in 0..rank.saturating_sub(2) {
        let inside = operand
            .dim(axis + 1)
            .saturating_mul(operand.stride(axis + 1));

        if operand.dim(axis) > 1 && operand.stride(axis) != inside {
            return Err(Error::argument(
                Gemm::NAME,
                format!(
                    "axis {axis} of the {name} advances by {} elements where the rows inside it \
                     span {inside}: its rows are not one stride apart, in the view {:?} with \
                     strides {:?}",
                    operand.stride(axis),
                    operand.dims(),
                    operand.strides()
                ),
            ));
        }
    }
    Ok(())
}

/// The elements between consecutive rows of a view.
fn row_stride(view: &Operand) -> u64 {
    if view.rank() >= 2 {
        view.stride(view.rank() - 2)
    } else {
        0
    }
}

/// A device address as the call structure's pointer.
fn pointer(operand: &Operand) -> *const c_void {
    operand.ptr.address() as usize as *const c_void
}

impl Kernel<Gemm> for CublasLt {
    fn launch(&self, args: Args) -> Result<()> {
        let shape = check(&args)?;

        // The products accumulate in FP32 and round once into the output's type. The contraction
        // length is not a constant: cuBLASLt takes `m`, `n` and `k` with the call, and the module
        // is the same code whatever they are.
        let module = compute::module(
            &CUBLAS_LT,
            &[
                ("UNISERVE_INPUT_TYPE", data_type(args.input.dtype)?.into()),
                ("UNISERVE_WEIGHT_TYPE", data_type(args.weight.dtype)?.into()),
                ("UNISERVE_ACCUMULATE_TYPE", "CUBLAS_COMPUTE_32F".into()),
                ("UNISERVE_OUTPUT_TYPE", data_type(args.out.dtype)?.into()),
                ("UNISERVE_KXN", (args.order == WeightOrder::KxN).into()),
                ("UNISERVE_BIAS", args.bias.is_some().into()),
            ],
        )?;

        // `check` holds every extent and stride within an `i64`.
        let mut call = Call {
            out: pointer(&args.out).cast_mut(),
            input: pointer(&args.input),
            weight: pointer(&args.weight),
            bias: args.bias.as_ref().map_or(std::ptr::null(), pointer),
            weight_scale: std::ptr::null(),
            input_scale: std::ptr::null(),
            m: shape.m as i64,
            n: shape.n as i64,
            k: shape.k as i64,
            input_row_stride: row_stride(&args.input) as i64,
            weight_row_stride: shape.weight_row_stride as i64,
            out_row_stride: row_stride(&args.out) as i64,
            alpha: args.alpha,
            error: [0; MESSAGE],
        };
        compute::launch(
            &module,
            LaunchGrid::linear(1)?,
            &mut [Arg::Native(&mut call)],
        )
    }
}

#[cfg(test)]
mod tests {
    use platform::DevicePtr;

    use super::*;

    fn matrix(shape: &[u64], strides: &[u64]) -> Operand {
        Operand::with_strides(DevicePtr::from_address(0x1000), DType::BF16, shape, strides)
    }

    /// Four rows of eight against a weight stored `[n, k]` with five outputs.
    fn product() -> Args {
        Args {
            input: matrix(&[4, 8], &[8, 1]),
            weight: matrix(&[5, 8], &[8, 1]),
            bias: None,
            out: matrix(&[4, 5], &[5, 1]),
            alpha: 1.0,
            order: WeightOrder::NxK,
        }
    }

    fn refusal(args: &Args) -> String {
        check(args).err().expect("the call is refused").to_string()
    }

    #[test]
    fn a_mixed_operand_pair_is_refused_by_name() {
        let mut args = product();
        args.input.dtype = DType::F32;
        let refused = refusal(&args);
        assert!(
            refused.contains("f32 input against bf16 weight"),
            "{refused}"
        );
    }

    #[test]
    fn rows_a_stride_apart_are_read_in_place() {
        let args = product();
        check(&args).unwrap();

        // Each operand as a window of a wider tensor: its rows keep the wider tensor's stride.
        let windows = Args {
            input: matrix(&[4, 8], &[12, 1]),
            weight: matrix(&[5, 8], &[16, 1]),
            out: matrix(&[4, 5], &[9, 1]),
            ..args.clone()
        };
        check(&windows).unwrap();

        // A batch folded into the rows: two members of two rows each, contiguous.
        let folded = Args {
            input: matrix(&[2, 2, 8], &[16, 8, 1]),
            ..args.clone()
        };
        check(&folded).unwrap();

        // The weight in the other order, `[k, n]`.
        let stored = Args {
            weight: matrix(&[8, 5], &[5, 1]),
            order: WeightOrder::KxN,
            ..args
        };
        check(&stored).unwrap();
    }

    #[test]
    fn a_weight_whose_last_axis_is_not_contiguous_is_refused() {
        let args = product();

        // `[k, n]` storage read as `[n, k]`: its transpose.
        let transposed = Args {
            weight: matrix(&[5, 8], &[1, 5]),
            ..args.clone()
        };
        let message = refusal(&transposed);
        assert!(
            message.contains("expected a unit stride on the weight's last axis, found 5"),
            "{message}"
        );

        // Every other column of a wider weight.
        let stepped = Args {
            weight: matrix(&[5, 8], &[16, 2]),
            ..args
        };
        let message = refusal(&stepped);
        assert!(message.contains("found 2"), "{message}");
    }

    #[test]
    fn a_row_stride_shorter_than_a_row_is_refused_for_every_operand() {
        let args = product();

        // One row repeated over the batch: a broadcast.
        let broadcast = Args {
            input: matrix(&[4, 8], &[0, 1]),
            ..args.clone()
        };
        let message = refusal(&broadcast);
        assert!(
            message.contains("the input's rows are 0 elements apart and 8 long"),
            "{message}"
        );

        // Rows that overlap.
        let overlapping = Args {
            weight: matrix(&[5, 8], &[4, 1]),
            ..args.clone()
        };
        let message = refusal(&overlapping);
        assert!(
            message.contains("the weight's rows are 4 elements apart and 8 long"),
            "{message}"
        );

        let out = Args {
            out: matrix(&[4, 5], &[0, 1]),
            ..args.clone()
        };
        let message = refusal(&out);
        assert!(
            message.contains("the out's rows are 0 elements apart and 5 long"),
            "{message}"
        );

        // A vector has no row axis to state a stride.
        let vector = Args {
            input: matrix(&[8], &[1]),
            out: matrix(&[1, 5], &[5, 1]),
            ..args
        };
        let message = refusal(&vector);
        assert!(
            message.contains("the input's rows are 0 elements apart"),
            "{message}"
        );
    }

    #[test]
    fn a_batch_whose_members_are_not_a_row_stride_apart_is_refused() {
        let args = product();

        // Two members of two rows, the members three rows apart.
        let spaced = Args {
            input: matrix(&[2, 2, 8], &[24, 8, 1]),
            ..args.clone()
        };
        let message = refusal(&spaced);
        assert!(
            message.contains("axis 0 of the input advances by 24 elements"),
            "{message}"
        );

        // One member repeated.
        let repeated = Args {
            input: matrix(&[2, 2, 8], &[0, 8, 1]),
            ..args
        };
        let message = refusal(&repeated);
        assert!(
            message.contains("axis 0 of the input advances by 0"),
            "{message}"
        );
    }
}
