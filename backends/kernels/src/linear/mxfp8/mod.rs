//! The native CUDA 13 cuBLASLt kernel of `ops::mxfp8::Mxfp8Gemm`.

use std::ffi::{c_char, c_void};

use ops::abi::{self, MESSAGE};
use ops::compute::{self, Arg, File, Source};
use ops::mxfp8::{Mxfp8Gemm, Mxfp8GemmArgs};
use ops::{Error, Kernel, LaunchGrid, NativeCall, Op, Operand, Registry, Result};
use tensor::DType;

const MXFP8_GEMM: Source = Source::Cuda {
    files: &[
        File {
            path: "build.py",
            text: include_str!("../../../../../packages/kernels/builtin-kernels/kernels/linear/mxfp8/build.py"),
        },
        File {
            path: "mxfp8_gemm.cu",
            text: include_str!("../../../../../packages/kernels/builtin-kernels/kernels/linear/mxfp8/mxfp8_gemm.cu"),
        },
        File {
            path: "mxfp8_gemm.h",
            text: include_str!("../../../../../packages/kernels/builtin-kernels/kernels/linear/mxfp8/mxfp8_gemm.h"),
        },
    ],
    module: "build",
};

pub(crate) fn register(registry: &mut Registry) {
    registry.kernel::<Mxfp8Gemm, _>(crate::PACKAGE, "", CublasLtMxfp8);
}

/// The call structure passed to `mxfp8_gemm.cu`'s `uniserve_launch` entry (`uniserve_mxfp8_gemm.h`).
#[repr(C)]
#[derive(abi::Layout)]
pub(crate) struct Call {
    /// `[m, groups * n]` row-major output (BF16 or F32).
    pub(crate) out: *mut c_void,
    /// `[m, groups * k]` row-major E4M3 activation codes.
    pub(crate) codes: *const c_void,
    /// `[m, groups * k / 32]` row-major U8 UE8M0 activation scales.
    pub(crate) a_scale: *const c_void,
    /// `[groups * n, k]` row-major E4M3 weights.
    pub(crate) weight: *const c_void,
    /// `[groups * (n / w_scale_block_n), k / 32]` row-major U8 UE8M0 weight scales.
    pub(crate) w_scale: *const c_void,
    /// Rows of activations and output.
    pub(crate) m: i64,
    /// Output columns per group.
    pub(crate) n: i64,
    /// Contraction width per group (multiple of 32).
    pub(crate) k: i64,
    /// Independent channel groups (`>= 1`).
    pub(crate) groups: i64,
    /// Elements between consecutive activation rows.
    pub(crate) a_row_stride: i64,
    /// Elements between consecutive activation scale rows.
    pub(crate) a_scale_stride: i64,
    /// Weight rows sharing each weight scale row (`1` for per-row or `32` for 32x32 blocks).
    pub(crate) w_scale_block_n: i64,
    /// Elements between consecutive output rows.
    pub(crate) out_row_stride: i64,
    /// Failure message on non-zero return.
    pub(crate) error: [c_char; MESSAGE],
}

impl NativeCall for Call {
    fn message(&self) -> Option<&str> {
        abi::message(&self.error)
    }
}

struct CublasLtMxfp8;

fn pointer(operand: &Operand) -> *const c_void {
    operand.ptr.address() as usize as *const c_void
}

impl Kernel<Mxfp8Gemm> for CublasLtMxfp8 {
    fn launch(&self, args: Mxfp8GemmArgs) -> Result<()> {
        const NAME: &str = Mxfp8Gemm::NAME;
        let (out_type, out_bytes) = match args.out.dtype {
            DType::BF16 => ("CUDA_R_16BF", 2_i64),
            DType::F32 => ("CUDA_R_32F", 4_i64),
            other => {
                return Err(Error::argument(
                    NAME,
                    format!("unsupported output dtype {}", abi::name(other)),
                ));
            }
        };
        if args.groups == 0 {
            return Err(Error::argument(NAME, "groups must be >= 1".to_owned()));
        }
        args.codes.require_rank(NAME, 2)?;
        args.a_scale.require_rank(NAME, 2)?;
        args.weight.require_rank(NAME, 2)?;
        args.w_scale.require_rank(NAME, 2)?;
        args.out.require_rank(NAME, 2)?;

        let m = args.codes.dim(0);
        let total_k = args.codes.dim(1);
        let total_n = args.weight.dim(0);
        let k = args.weight.dim(1);
        if total_k != args.groups * k || !total_n.is_multiple_of(args.groups) {
            return Err(Error::argument(
                NAME,
                format!(
                    "mismatched grouped shapes: codes [{m}, {total_k}], weight [{total_n}, {k}], groups {}",
                    args.groups
                ),
            ));
        }
        let n = total_n / args.groups;
        if !k.is_multiple_of(32) {
            return Err(Error::argument(
                NAME,
                format!("contraction width {k} must be a multiple of 32"),
            ));
        }
        let k_sf = k / 32;
        args.codes.require_row(NAME, DType::F8E4M3, total_k)?;
        args.a_scale.require_shape(NAME, &[m, args.groups * k_sf])?;
        args.a_scale
            .require_row(NAME, DType::U8, args.groups * k_sf)?;
        args.weight.require_row(NAME, DType::F8E4M3, k)?;
        if !args.weight.is_row_major() {
            return Err(Error::argument(
                NAME,
                "weight must be contiguous row-major".to_owned(),
            ));
        }
        args.w_scale.require_row(NAME, DType::U8, k_sf)?;
        if !args.w_scale.is_row_major() {
            return Err(Error::argument(
                NAME,
                "w_scale must be contiguous row-major".to_owned(),
            ));
        }
        let w_scale_rows = args.w_scale.dim(0);
        let w_scale_block_n = if w_scale_rows == total_n {
            1_i64
        } else if n.is_multiple_of(32) && w_scale_rows == args.groups * (n / 32) {
            32_i64
        } else {
            return Err(Error::argument(
                NAME,
                format!(
                    "w_scale rows {w_scale_rows} do not match total_n {total_n} (block 1 or 32)"
                ),
            ));
        };
        args.out.require_shape(NAME, &[m, total_n])?;
        args.out.require_row(NAME, args.out.dtype, total_n)?;

        let module = compute::module(
            &MXFP8_GEMM,
            &[
                ("UNISERVE_OUTPUT_TYPE", out_type.into()),
                ("UNISERVE_OUTPUT_BYTES", out_bytes.into()),
            ],
        )?;
        let mut call = Call {
            out: pointer(&args.out).cast_mut(),
            codes: pointer(&args.codes),
            a_scale: pointer(&args.a_scale),
            weight: pointer(&args.weight),
            w_scale: pointer(&args.w_scale),
            m: m as i64,
            n: n as i64,
            k: k as i64,
            groups: args.groups as i64,
            a_row_stride: args.codes.stride(0) as i64,
            a_scale_stride: args.a_scale.stride(0) as i64,
            w_scale_block_n,
            out_row_stride: args.out.stride(0) as i64,
            error: [0; MESSAGE],
        };
        compute::launch(
            &module,
            LaunchGrid::linear(1)?,
            &mut [Arg::Native(&mut call)],
        )
    }
}
