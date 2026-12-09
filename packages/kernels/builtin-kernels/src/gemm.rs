//! Native cuBLASLt and Blackwell PDL small-M BF16 GEMM dispatch for built-in kernels.

use hlse::compute::{Arg, Constant, Grid, Source, Started, Value};
use hlse::tensor::{DType, Tensor};
use hlse::{Error, Result, compute};

use crate::triton::{row_stride, rows};

/// Embedded cuBLASLt native GEMM module (`module.so` + `metadata.json`), launched via the exact
/// same positional `compute::launch` interface as Triton cubins.
const GEMM_SOURCE: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("build.py", "linear/gemm/build.py"),
        hlse::kernel_file!("gemm.cpp", "linear/gemm/gemm.cpp"),
        hlse::kernel_file!("gemm.h", "linear/gemm/gemm.h"),
    ],
    module: "build",
};

/// Native PDL `relu2` activation + cuBLASLt linear projection (`module.so` + `metadata.json`):
/// runs both the activation kernel and `cuBLASLt` on the same stream so a single `compute::launch`
/// serves synchronous `ActLinear` and a single `compute::start` runs the whole shared-expert
/// activation + down projection on the forward's branch stream.
const ACT_LINEAR_SOURCE: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("build.py", "linear/gemm/act_linear_build.py"),
        hlse::kernel_file!("act_linear.cu", "linear/gemm/act_linear.cu"),
        hlse::kernel_file!("act_linear.h", "linear/gemm/act_linear.h"),
        hlse::kernel_file!("gemm.cpp", "linear/gemm/gemm.cpp"),
        hlse::kernel_file!("gemm.h", "linear/gemm/gemm.h"),
    ],
    module: "build",
};

/// Blackwell PDL-enabled small-M BF16 GEMV and warp-MMA GEMM (`small_bf16.cu`).
const SMALL_BF16_GEMM_SOURCE: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("build.py", "linear/gemm/small_bf16_build.py"),
        hlse::kernel_file!("small_bf16.cu", "linear/gemm/small_bf16.cu"),
    ],
    module: "build",
};

/// The bytes of device scratch every cuBLASLt product is offered (`gemm.h`'s `workspace`), the
/// most the algorithm its heuristic chooses may use: cuBLAS's recommended workspace for Hopper
/// and Blackwell, 32 MiB. The product takes it as a temporary of the forward that launches it,
/// so the workspace lies in that forward's memory (a runner's region, which its profile run
/// sizes) and no two forwards share it.
pub(crate) const CUBLAS_WORKSPACE: usize = 32 << 20;

/// The factors that decode a per-tensor FP8 product's operands: `[1]` F32 device values, the
/// weight's then the input's, which cuBLASLt multiplies the FP32 product by.
pub(crate) type OperandScales<'a> = (&'a Tensor, &'a Tensor);

/// Returns the cuBLASLt CUDA data type constant string for `dtype`.
fn cublas_type(dtype: DType) -> Result<&'static str> {
    match dtype {
        DType::Bf16 => Ok("CUDA_R_16BF"),
        DType::F16 => Ok("CUDA_R_16F"),
        DType::F32 => Ok("CUDA_R_32F"),
        DType::Fp8 => Ok("CUDA_R_8F_E4M3"),
        other => Err(Error::new(format!(
            "gemm supports bf16, f16, f32 or fp8 (e4m3), not {}",
            other.name()
        ))),
    }
}

/// Launches `gemm.cpp` through cuBLASLt with explicit dimensions and optional strided-batch
/// geometry (`Some((batch, (in_batch_stride, w_batch_stride, out_batch_stride)))`).
fn launch_cublaslt_gemm(
    (input, weight, out): (&Tensor, &Tensor, &mut Tensor),
    (bias, scales): (Option<&Tensor>, Option<OperandScales<'_>>),
    (m, n, k): (usize, usize, usize),
    (in_stride, w_stride, out_stride): (usize, usize, usize),
    batched: Option<(usize, (usize, usize, usize))>,
    (kxn, alpha): (bool, f32),
) -> Result<()> {
    let (batch, (in_batch_stride, w_batch_stride, out_batch_stride)) =
        batched.unwrap_or((1, (0, 0, 0)));
    let in_ty = cublas_type(input.dtype())?;
    let w_ty = cublas_type(weight.dtype())?;
    let out_ty = cublas_type(out.dtype())?;
    let constants: [Constant; 6] = [
        ("HLSE_INPUT_TYPE", Value::Text(in_ty)),
        ("HLSE_WEIGHT_TYPE", Value::Text(w_ty)),
        ("HLSE_ACCUMULATE_TYPE", Value::Text("CUBLAS_COMPUTE_32F")),
        ("HLSE_OUTPUT_TYPE", Value::Text(out_ty)),
        ("HLSE_KXN", Value::Bool(kxn)),
        ("HLSE_BIAS", Value::Bool(bias.is_some())),
    ];
    let program = compute::module(GEMM_SOURCE, &constants)?;

    // An absent operand is a null pointer, which the module reads as none.
    let (weight_scale, input_scale) = scales.unzip();
    let mut workspace = Tensor::temporary(&[CUBLAS_WORKSPACE], DType::U8);
    compute::launch(
        &program,
        Grid::linear(1),
        &mut [
            Arg::Write(out),
            Arg::Read(input),
            Arg::Read(weight),
            bias.map_or(Arg::from(0), Arg::Read),
            weight_scale.map_or(Arg::from(0), Arg::Read),
            input_scale.map_or(Arg::from(0), Arg::Read),
            Arg::Write(&mut workspace),
            Arg::from(m),
            Arg::from(n),
            Arg::from(k),
            Arg::from(in_stride),
            Arg::from(w_stride),
            Arg::from(out_stride),
            Arg::from(CUBLAS_WORKSPACE),
            Arg::from(batch),
            Arg::from(in_batch_stride),
            Arg::from(w_batch_stride),
            Arg::from(out_batch_stride),
            Arg::from(alpha),
        ],
    )
}

/// Launches a dense product `out = alpha · input @ weight^T (+ bias)`.
///
/// On Blackwell (`SM >= 10.0`), small-batch BF16 `NxK` projections without bias or FP8 scales
/// (`m <= 8`, `n <= 8192`, 8-element aligned strides) dispatch to the PDL-enabled kernels of
/// `small_bf16.cu`, overlapping weight loads with the upstream kernel's tail and launching
/// downstream PDL kernels without a full CUDA grid barrier. All other shapes, dtypes, and
/// architectures execute through cuBLASLt (`gemm.cpp`).
pub(crate) fn launch_gemm(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    scales: Option<OperandScales<'_>>,
    out: &mut Tensor,
    kxn: bool,
    alpha: f32,
) -> Result<()> {
    let m = rows(&input.shape());
    let k = input.width();
    let n = if kxn {
        weight.width()
    } else {
        rows(&weight.shape())
    };
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }

    let in_stride = row_stride(input);
    let w_stride = row_stride(weight);
    let out_stride = row_stride(out);

    if !kxn
        && bias.is_none()
        && scales.is_none()
        && input.dtype() == DType::Bf16
        && weight.dtype() == DType::Bf16
        && out.dtype() == DType::Bf16
        && m <= 8
        && n <= 8192
        && in_stride.is_multiple_of(8)
        && w_stride.is_multiple_of(8)
        && crate::triton::capability_at_least(10, 0)
    {
        let weight_elems = n.saturating_mul(k);
        // Narrow small-batch projections (`n <= 1024`, `<= 8 MiB` weights, `m <= 4`) use the
        // 256-bit zero-smem GEMV (`m`-invariant across `1..=4` for lossless speculation).
        if m <= 4 && n <= 1024 && k >= 64 && k.is_multiple_of(8) && weight_elems <= 4_194_304 {
            let (rows_per_cta, kernel) = if k >= 1024 {
                (
                    1usize,
                    match m {
                        1 => "hlse_gemv_bf16_m1_r1",
                        4 => "hlse_gemv_bf16_m4_r1",
                        _ => "hlse_gemv_bf16_m8_r1",
                    },
                )
            } else if k >= 512 {
                (
                    2usize,
                    match m {
                        1 => "hlse_gemv_bf16_m1_r2",
                        4 => "hlse_gemv_bf16_m4_r2",
                        _ => "hlse_gemv_bf16_m8_r2",
                    },
                )
            } else {
                (
                    4usize,
                    match m {
                        1 => "hlse_gemv_bf16_m1_r4",
                        4 => "hlse_gemv_bf16_m4_r4",
                        _ => "hlse_gemv_bf16_m8_r4",
                    },
                )
            };
            let program =
                compute::module(SMALL_BF16_GEMM_SOURCE, &[("KERNEL", Value::Text(kernel))])?;
            return compute::launch(
                &program,
                Grid::linear(n.div_ceil(rows_per_cta)),
                &mut [
                    Arg::Read(input),
                    Arg::Read(weight),
                    Arg::Write(out),
                    Arg::from(m as i32),
                    Arg::from(n as i32),
                    Arg::from(k as i32),
                    Arg::from(in_stride as i64),
                    Arg::from(w_stride as i64),
                    Arg::from(out_stride as i64),
                    Arg::from(alpha),
                ],
            );
        }
        // Wide/medium `1 <= m <= 8` projections (`<= 32 MiB` weights, `k >= 512`, `k % 64 == 0`)
        // use the zero-SMEM-mainloop ping-pong `mma.sync.m16n8k16` kernel (`pin_before_wait` +
        // `launder`). Selection depends only on `(n, k)` so `m = 1` (no-draft) and `m = 4`
        // (speculative verify) execute the exact same kernel and reduction order.
        if k >= 512 && k.is_multiple_of(64) && weight_elems <= 16_777_216 {
            let kernel = if n <= 2048 && k >= 1024 {
                "hlse_gemm_bf16_m8_kw16"
            } else {
                "hlse_gemm_bf16_m8_kw8"
            };
            let program =
                compute::module(SMALL_BF16_GEMM_SOURCE, &[("KERNEL", Value::Text(kernel))])?;
            return compute::launch(
                &program,
                Grid::linear(n.div_ceil(8)),
                &mut [
                    Arg::Read(input),
                    Arg::Read(weight),
                    Arg::Write(out),
                    Arg::from(m as i32),
                    Arg::from(n as i32),
                    Arg::from(k as i32),
                    Arg::from(in_stride as i64),
                    Arg::from(w_stride as i64),
                    Arg::from(out_stride as i64),
                    Arg::from(alpha),
                ],
            );
        }
    }

    launch_cublaslt_gemm(
        (input, weight, out),
        (bias, scales),
        (m, n, k),
        (in_stride, w_stride, out_stride),
        None,
        (kxn, alpha),
    )
}

/// Launches a strided-batched matrix product `out[b] = alpha · input[b] @ weight[b]` (with
/// `weight_batch_stride == 0` broadcasting a single weight matrix across the batch) in a single
/// cuBLASLt call.
pub(crate) fn launch_batched_gemm(
    input: &Tensor,
    weight: &Tensor,
    out: &mut Tensor,
    (batch, m, n, k): (usize, usize, usize, usize),
    batch_strides: (usize, usize, usize),
    kxn: bool,
    alpha: f32,
) -> Result<()> {
    if batch == 0 || m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    let in_stride = row_stride(input);
    let w_stride = row_stride(weight);
    let out_stride = row_stride(out);
    launch_cublaslt_gemm(
        (input, weight, out),
        (None, None),
        (m, n, k),
        (in_stride, w_stride, out_stride),
        Some((batch, batch_strides)),
        (kxn, alpha),
    )
}

/// Builds the compiled module and positional argument list for native PDL `relu2` + cuBLASLt
/// (`ACT_LINEAR_SOURCE`). Callers pass owned `activated` (`[m, k]` BF16) and `workspace`
/// (`[CUBLAS_WORKSPACE]` U8) scratch buffers so `compute::start` can hold both until `.wait()`.
fn act_linear_relu2_call<'a>(
    input: &'a Tensor,
    weight: &'a Tensor,
    out: &'a mut Tensor,
    activated: &'a mut Tensor,
    workspace: &'a mut Tensor,
    kxn: bool,
    alpha: f32,
) -> Result<(compute::Module, Vec<Arg<'a>>)> {
    let pre_f32 = match input.dtype() {
        DType::Bf16 => false,
        DType::F32 => true,
        other => {
            return Err(Error::new(format!(
                "act_linear: native relu2 supports bf16 or f32 input, not {}",
                other.name()
            )));
        }
    };
    let m = rows(&input.shape());
    let k = input.width();
    let n = if kxn {
        weight.width()
    } else {
        rows(&weight.shape())
    };
    let in_stride = row_stride(input);
    let w_stride = row_stride(weight);
    let out_stride = row_stride(out);
    let constants: [Constant; 2] = [
        ("HLSE_PRE_INPUT_F32", Value::Bool(pre_f32)),
        ("HLSE_KXN", Value::Bool(kxn)),
    ];
    let program = compute::module(ACT_LINEAR_SOURCE, &constants)?;
    let args = vec![
        Arg::Write(out),
        Arg::Read(input),
        Arg::Read(weight),
        Arg::Write(activated),
        Arg::Write(workspace),
        Arg::from(m),
        Arg::from(n),
        Arg::from(k),
        Arg::from(in_stride),
        Arg::from(w_stride),
        Arg::from(out_stride),
        Arg::from(CUBLAS_WORKSPACE),
        Arg::from(alpha),
    ];
    Ok((program, args))
}

/// Launches native PDL `relu2` + cuBLASLt projection synchronously on the forward's stream.
pub(crate) fn launch_act_linear_relu2(
    input: &Tensor,
    weight: &Tensor,
    out: &mut Tensor,
    kxn: bool,
    alpha: f32,
) -> Result<()> {
    let m = rows(&input.shape());
    let k = input.width();
    let n = if kxn {
        weight.width()
    } else {
        rows(&weight.shape())
    };
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    let mut activated = Tensor::temporary(&[m, k], DType::Bf16);
    let mut workspace = Tensor::temporary(&[CUBLAS_WORKSPACE], DType::U8);
    let (program, mut args) = act_linear_relu2_call(
        input,
        weight,
        out,
        &mut activated,
        &mut workspace,
        kxn,
        alpha,
    )?;
    compute::launch(&program, Grid::linear(1), &mut args)
}

/// Starts native PDL `relu2` + cuBLASLt projection on the forward's branch stream (`compute::start`).
///
/// The caller owns `activated` (`[m, k]` BF16) and `workspace` (`[CUBLAS_WORKSPACE]` U8) for the
/// lifetime of the returned [`Started`] handle and calls [`Started::wait`] before reading `out` or
/// dropping the scratch buffers.
pub(crate) fn start_act_linear_relu2<'a>(
    input: &'a Tensor,
    weight: &'a Tensor,
    out: &'a mut Tensor,
    activated: &'a mut Tensor,
    workspace: &'a mut Tensor,
    kxn: bool,
    alpha: f32,
) -> Result<Started<'a>> {
    let (program, args) =
        act_linear_relu2_call(input, weight, out, activated, workspace, kxn, alpha)?;
    compute::start(&program, Grid::linear(1), args)
}
