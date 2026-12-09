//! Dense (`Gemm`) and block-scaled MXFP8 (`Mxfp8Gemm`) matrix-multiplication kernels.

use hlse::compute::{Arg, Constant, Grid, Source, Value};
use hlse::kernel::Kernel;
use hlse::tensor::{DType, Tensor};
use hlse::{Error, Result, compute, register};
use layers::ops::{Gemm, GemmArgs, Mxfp8Gemm, Mxfp8GemmArgs};

use crate::gemm::{CUBLAS_WORKSPACE, launch_gemm};
use crate::triton::{row_stride, rows};

const MXFP8_GEMM_SOURCE: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("build.py", "linear/mxfp8/build.py"),
        hlse::kernel_file!("mxfp8_gemm.cu", "linear/mxfp8/mxfp8_gemm.cu"),
        hlse::kernel_file!("mxfp8_gemm.h", "linear/mxfp8/mxfp8_gemm.h"),
    ],
    module: "build",
};

struct BuiltinGemm;
impl Kernel<Gemm> for BuiltinGemm {
    fn launch(&self, a: GemmArgs<'_>) -> Result<()> {
        launch_gemm(
            a.input,
            a.weight,
            a.bias,
            None,
            a.out,
            a.order == layers::ops::WeightOrder::KxN,
            a.alpha,
        )
    }
}

struct BuiltinMxfp8Gemm;
impl Kernel<Mxfp8Gemm> for BuiltinMxfp8Gemm {
    fn launch(&self, a: Mxfp8GemmArgs<'_>) -> Result<()> {
        if a.groups == 0 {
            return Err(Error::new("mxfp8_gemm requires groups >= 1"));
        }
        let (out_type, out_bytes) = match a.out.dtype() {
            DType::Bf16 => ("CUDA_R_16BF", 2_i64),
            DType::F32 => ("CUDA_R_32F", 4_i64),
            other => {
                return Err(Error::new(format!(
                    "mxfp8_gemm supports bf16 or f32 output, not {}",
                    other.name()
                )));
            }
        };
        let m = rows(&a.codes.shape());
        let total_k = a.codes.width();
        let total_n = a.weight.len();
        let k = a.weight.width();
        if m == 0 || total_n == 0 || k == 0 {
            return Ok(());
        }
        if total_k != a.groups * k || !total_n.is_multiple_of(a.groups) {
            return Err(Error::new(format!(
                "mxfp8_gemm shape mismatch: codes [{m}, {total_k}], weight [{total_n}, {k}], groups {}",
                a.groups
            )));
        }
        if !k.is_multiple_of(32) {
            return Err(Error::new(format!(
                "mxfp8_gemm contraction width {k} must be a multiple of 32"
            )));
        }
        let n = total_n / a.groups;
        let k_sf = k / 32;
        let w_scale_rows = a.w_scale.len();
        // Weight scales either as the checkpoint states them (one row per weight row, or per
        // block of 32), which every call expands and swizzles, or already in cuBLASLt's 128x4
        // layout one row per weight row (`Mxfp8Gemm::WEIGHT_SCALES`, 1D), which it reads as they
        // are (`w_scale_block_n == 0`).
        let arranged = a.groups * n.next_multiple_of(128) * k_sf.next_multiple_of(4);
        let w_scale_block_n = if a.w_scale.shape().len() == 1 {
            if w_scale_rows != arranged || a.w_scale.dtype() != DType::E8m0 {
                return Err(Error::new(format!(
                    "mxfp8_gemm arranged 1D w_scale mismatch: got [{w_scale_rows}] ({}), expected \
                     [{arranged}] (e8m0)",
                    a.w_scale.dtype().name()
                )));
            }
            0usize
        } else if w_scale_rows == total_n {
            1usize
        } else if n.is_multiple_of(32) && w_scale_rows == a.groups * (n / 32) {
            32usize
        } else {
            return Err(Error::new(format!(
                "mxfp8_gemm w_scale rows {w_scale_rows} do not match total_n {total_n} (block 1 or 32)"
            )));
        };

        // Accept either row-major ND `[..., groups * k_sf]` activation scales (swizzled on stream)
        // or pre-swizzled 1D `[groups * ceil128(m) * ceil4(k_sf)]` NVIDIA 128x4 `VEC32_UE8M0`
        // scales (`a_scale_stride == 0` signals `mxfp8_gemm.cu` to skip `swizzle_a_scale`).
        let a_scale_shape = a.a_scale.shape();
        let a_scale_stride = if a_scale_shape.len() == 1 {
            let expected = a.groups * m.next_multiple_of(128) * k_sf.next_multiple_of(4);
            if a_scale_shape[0] != expected || a.a_scale.dtype() != DType::E8m0 {
                return Err(Error::new(format!(
                    "mxfp8_gemm pre-swizzled 1D a_scale mismatch: got {:?} ({}), expected [{expected}] (e8m0)",
                    a_scale_shape,
                    a.a_scale.dtype().name()
                )));
            }
            0usize
        } else {
            if rows(&a_scale_shape) != m
                || a.a_scale.width() != a.groups * k_sf
                || a.a_scale.dtype() != DType::E8m0
            {
                return Err(Error::new(format!(
                    "mxfp8_gemm a_scale mismatch: got {:?} ({}), expected [{m}, {}] (e8m0)",
                    a_scale_shape,
                    a.a_scale.dtype().name(),
                    a.groups * k_sf
                )));
            }
            let stride = row_stride(a.a_scale);
            if stride == 0 {
                return Err(Error::new(
                    "mxfp8_gemm non-1D a_scale must have non-zero row stride",
                ));
            }
            stride
        };

        let constants: [Constant; 2] = [
            ("HLSE_OUTPUT_TYPE", Value::Text(out_type)),
            ("HLSE_OUTPUT_BYTES", Value::Integer(out_bytes)),
        ];
        let a_row_stride = row_stride(a.codes);
        let out_row_stride = row_stride(a.out);

        // The module's device scratch is this forward's (`mxfp8_gemm.h`): both operands' scales
        // in cuBLASLt's 128x4 `VEC32_UE8M0` layout, rows padded to tiles of 128 and scale
        // columns to groups of 4, and the cuBLASLt workspace.
        let scale_columns = (k / 32).next_multiple_of(4);
        let mut swizzled_a_scale = Tensor::temporary(
            &[a.groups * m.next_multiple_of(128) * scale_columns],
            DType::E8m0,
        );
        let mut swizzled_w_scale = Tensor::temporary(
            &[match w_scale_block_n {
                0 => 1,
                _ => a.groups * n.next_multiple_of(128) * scale_columns,
            }],
            DType::E8m0,
        );
        let mut workspace = Tensor::temporary(&[CUBLAS_WORKSPACE], DType::U8);

        let program = compute::module(MXFP8_GEMM_SOURCE, &constants)?;
        compute::launch(
            &program,
            Grid::linear(1),
            &mut [
                Arg::Write(a.out),
                Arg::Read(a.codes),
                Arg::Read(a.a_scale),
                Arg::Read(a.weight),
                Arg::Read(a.w_scale),
                Arg::Write(&mut swizzled_a_scale),
                Arg::Write(&mut swizzled_w_scale),
                Arg::Write(&mut workspace),
                Arg::from(m),
                Arg::from(n),
                Arg::from(k),
                Arg::from(a.groups),
                Arg::from(a_row_stride),
                Arg::from(a_scale_stride),
                Arg::from(w_scale_block_n),
                Arg::from(out_row_stride),
                Arg::from(CUBLAS_WORKSPACE),
            ],
        )
    }
}

pub(super) fn register() {
    register::kernel::<Gemm>("", BuiltinGemm);
    register::kernel::<Mxfp8Gemm>("", BuiltinMxfp8Gemm);
}
