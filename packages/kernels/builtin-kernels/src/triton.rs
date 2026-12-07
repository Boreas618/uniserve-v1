//! Shared Triton/CUDA source descriptors, type helpers, strided traversal helpers, and shape
//! arithmetic for built-in kernels compiled into `hlse-builtins`.

use hlse::compute::{Arg, Constant, File, Grid, Source, Started, Value};
use hlse::primitives::{CopyStrided, CopyStridedArgs, Fill, FillArgs};
use hlse::tensor::{DType, Tensor};
use hlse::{Error, Result, abi, compute, kernel};
use layers::ops::activation;

pub(crate) const I32_ARG: Value = Value::Type {
    name: "i32",
    aligned: false,
};

pub(crate) const U32_ARG: Value = Value::Type {
    name: "u32",
    aligned: false,
};

pub(crate) const I64_ARG: Value = Value::Type {
    name: "i64",
    aligned: false,
};

pub(crate) const U64_ARG: Value = Value::Type {
    name: "u64",
    aligned: false,
};

pub(crate) const F32_ARG: Value = Value::Type {
    name: "fp32",
    aligned: false,
};

pub(crate) const I32_PTR_UNALIGNED: Value = Value::Type {
    name: "*i32",
    aligned: false,
};

pub(crate) const I32_PTR: Value = Value::Type {
    name: "*i32",
    aligned: true,
};

pub(crate) const I64_PTR_UNALIGNED: Value = Value::Type {
    name: "*i64",
    aligned: false,
};

pub(crate) const F32_PTR: Value = Value::Type {
    name: "*fp32",
    aligned: true,
};

pub(crate) const F32_PTR_UNALIGNED: Value = Value::Type {
    name: "*fp32",
    aligned: false,
};

/// A tensor a kernel reads when it is bound, as a launch argument: a null pointer for an unbound
/// one (no bias, no tensor scale, a live count where every row holds a token).
pub(crate) fn bound(tensor: &Tensor) -> Arg<'_> {
    match tensor.is_bound() {
        true => Arg::Read(tensor),
        false => Arg::from(0),
    }
}

/// Returns Triton pointer type name for `dtype`.
pub(crate) const fn ptr_name(dtype: DType) -> &'static str {
    match dtype {
        DType::Bf16 => "*bf16",
        DType::F16 => "*fp16",
        DType::F32 => "*fp32",
        DType::Fp8 => "*fp8e4nv",
        DType::I32 => "*i32",
        DType::I64 => "*i64",
        DType::U32 => "*u32",
        // Triton has no E8M0 element: a block scale is addressed as its byte.
        DType::U8 | DType::E8m0 => "*u8",
        DType::I8 => "*i8",
        DType::I16 => "*i16",
        DType::F64 => "*fp64",
    }
}

/// Returns aligned Triton pointer type metadata for `dtype`.
pub(crate) const fn ptr(dtype: DType) -> Value {
    Value::Type {
        name: ptr_name(dtype),
        aligned: true,
    }
}

/// Returns unaligned Triton pointer type metadata for `dtype`.
pub(crate) const fn ptr_unaligned(dtype: DType) -> Value {
    Value::Type {
        name: ptr_name(dtype),
        aligned: false,
    }
}

/// An `i32` row width constant, marked aligned when a multiple of 16.
pub(crate) const fn extent(value: usize) -> Value {
    Value::Type {
        name: "i32",
        aligned: value.is_multiple_of(16),
    }
}

/// Row tile size for row-wise reductions (whole row rounded up to power of two).
pub(crate) fn row_tile(columns: usize) -> usize {
    columns.max(1).next_power_of_two()
}

/// The warps of a row program over a row tile: 8 from a tile of 2048 up, 4 below.
pub(crate) const fn row_warps(tile: usize) -> i64 {
    if tile >= 2048 { 8 } else { 4 }
}

/// Whether elements of `shape` at `strides` follow each other in row-major order, as the tensor
/// library states contiguity: an axis of one element is never stepped over, so it may carry any
/// stride (a transposed `[1, n]` view is the contiguous `[n, 1]`).
pub(crate) fn row_major(shape: &[usize], strides: &[usize]) -> bool {
    let mut expected = 1;
    for (&extent, &stride) in shape.iter().zip(strides).rev() {
        if extent != 1 && stride != expected {
            return false;
        }
        expected *= extent;
    }
    shape.len() == strides.len()
}

/// Row-major contiguous strides for `shape`.
pub(crate) fn contiguous_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; shape.len()];
    let mut acc = 1usize;
    for axis in (0..shape.len()).rev() {
        strides[axis] = acc;
        acc = acc.saturating_mul(shape[axis]);
    }
    strides
}

/// Native C ABI element-type code matching `ops::abi::ElementType` (`hlse_abi.h`).
pub(crate) const fn native_dtype_code(dtype: DType) -> usize {
    match dtype {
        DType::U8 => 0,
        DType::I32 => 1,
        DType::I64 => 2,
        DType::F16 => 3,
        DType::Bf16 => 4,
        DType::F32 => 5,
        DType::Fp8 => 6,
        DType::I16 => 8,
        DType::U32 => 9,
        DType::F64 => 10,
        DType::I8 => 11,
        DType::E8m0 => 12,
    }
}

/// Element-type spelling expected by native/CuTe-DSL compile constants (`ops::abi::name`).
pub(crate) const fn abi_dtype_name(dtype: DType) -> &'static str {
    match dtype {
        DType::Bf16 => "bf16",
        DType::F16 => "f16",
        DType::F32 => "f32",
        DType::Fp8 => "f8e4m3",
        DType::I32 => "i32",
        DType::I64 => "i64",
        DType::U32 => "u32",
        DType::U8 => "u8",
        DType::I16 => "i16",
        DType::F64 => "f64",
        DType::I8 => "i8",
        DType::E8m0 => "f8e8m0",
    }
}

/// The name a gated program evaluates activation `code` (`layers::ops::activation`) by: the
/// names of `act_and_mul.py`'s `activate`, which every gated Triton program shares.
pub(crate) fn activation_name(code: usize) -> Result<&'static str> {
    match code {
        activation::SILU => Ok("silu"),
        activation::GELU => Ok("gelu"),
        activation::GELU_TANH => Ok("gelu_tanh"),
        activation::SIGMOID => Ok("sigmoid"),
        activation::RELU2 => Ok("relu2"),
        other => Err(Error::new(format!("unknown activation code {other}"))),
    }
}

/// Returns the cuBLASLt CUDA data type constant string for `dtype`.
pub(crate) fn cublas_type(dtype: DType) -> Result<&'static str> {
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

/// Decodes a wire dtype code into [`DType`].
pub(crate) fn dtype_of(code: usize) -> Result<DType> {
    abi::dtype_of(code as u32)
        .ok_or_else(|| Error::new(format!("unknown element type code {code}")))
}

/// Parses a comma- or semicolon-separated list of integer extents.
pub(crate) fn parse_extents(text: &str) -> Result<Vec<usize>> {
    if text.trim().is_empty() {
        return Ok(Vec::new());
    }
    text.split([',', ';'])
        .map(|part| {
            part.trim()
                .parse::<usize>()
                .map_err(|_| Error::new(format!("invalid extent list `{text}`")))
        })
        .collect()
}

/// Parses a comma-separated list of `start..end` integer ranges.
pub(crate) fn parse_ranges(text: &str) -> Result<Vec<(usize, usize)>> {
    if text.trim().is_empty() {
        return Ok(Vec::new());
    }
    text.split(',')
        .map(|part| {
            let trimmed = part.trim();
            let (start, end) = trimmed
                .split_once("..")
                .ok_or_else(|| Error::new(format!("invalid range `{trimmed}` in `{text}`")))?;
            let start = start
                .trim()
                .parse::<usize>()
                .map_err(|_| Error::new(format!("invalid range start in `{text}`")))?;
            let end = end
                .trim()
                .parse::<usize>()
                .map_err(|_| Error::new(format!("invalid range end in `{text}`")))?;
            if end < start {
                return Err(Error::new(format!(
                    "inverted range `{start}..{end}` in `{text}`"
                )));
            }
            Ok((start, end))
        })
        .collect()
}

/// Product of all extents in `shape`.
pub(crate) fn numel(shape: &[usize]) -> usize {
    shape.iter().product()
}

/// Product of all extents before the last axis.
pub(crate) fn rows(shape: &[usize]) -> usize {
    shape
        .split_last()
        .map_or(1, |(_, init)| init.iter().product())
}

/// Last axis extent, or 0 for empty shape.
pub(crate) fn cols(shape: &[usize]) -> usize {
    shape.last().copied().unwrap_or(0)
}

/// Row-major contiguous stride of axis `rank - 2`, or `cols` for 1-D views.
pub(crate) fn row_stride(tensor: &Tensor) -> usize {
    let strides = tensor.strides();
    if strides.len() >= 2 {
        strides[strides.len() - 2]
    } else {
        tensor.width()
    }
}

/// Embedded cuBLASLt native GEMM module (`module.so` + `metadata.json`), launched via the exact
/// same positional `compute::launch` interface as Triton cubins.
pub(crate) const GEMM_SOURCE: Source = Source::Cuda {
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
pub(crate) const ACT_LINEAR_SOURCE: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("build.py", "linear/gemm/act_linear_build.py"),
        hlse::kernel_file!("act_linear.cu", "linear/gemm/act_linear.cu"),
        hlse::kernel_file!("act_linear.h", "linear/gemm/act_linear.h"),
        hlse::kernel_file!("gemm.cpp", "linear/gemm/gemm.cpp"),
        hlse::kernel_file!("gemm.h", "linear/gemm/gemm.h"),
    ],
    module: "build",
};

/// The bytes of device scratch every cuBLASLt product is offered (`gemm.h`'s `workspace`), the
/// most the algorithm its heuristic chooses may use: cuBLAS's recommended workspace for Hopper
/// and Blackwell, 32 MiB. The product takes it as a temporary of the forward that launches it,
/// so the workspace lies in that forward's memory (a runner's region, which its profile run
/// sizes) and no two forwards share it.
pub(crate) const CUBLAS_WORKSPACE: usize = 32 << 20;

/// Blackwell PDL-enabled small-M BF16 GEMV and warp-MMA GEMM (`small_bf16.cu`).
pub(crate) const SMALL_BF16_GEMM_SOURCE: Source = Source::Cuda {
    files: &[
        hlse::kernel_file!("build.py", "linear/gemm/small_bf16_build.py"),
        hlse::kernel_file!("small_bf16.cu", "linear/gemm/small_bf16.cu"),
    ],
    module: "build",
};

/// The factors that decode a per-tensor FP8 product's operands: `[1]` F32 device values, the
/// weight's then the input's, which cuBLASLt multiplies the FP32 product by.
pub(crate) type OperandScales<'a> = (&'a Tensor, &'a Tensor);

/// Launches a dense product `out = alpha · input @ weight^T (+ bias)`.
///
/// Small-batch BF16 `NxK` projections without bias or FP8 scales (`m <= 8`, `n <= 8192`,
/// 8-element aligned strides) dispatch to the Blackwell PDL-enabled kernels of `small_bf16.cu`,
/// overlapping weight loads with the upstream kernel's tail and launching downstream PDL kernels
/// without a full CUDA grid barrier: narrow light projections (`m <= 4`, `n <= 1024`, `<= 8 MiB`
/// of weights) to the zero-smem GEMV, and the rest with `k >= 512`, `k % 64 == 0` and `<= 32 MiB`
/// of weights to the warp-MMA `m8_kw8`/`m8_kw16` kernels. The kernel depends only on `(n, k)`
/// within each `m` range, so a no-draft step (`m = 1`) and a speculative verification of up to
/// four rows reduce in the same order. All other shapes and dtypes execute through cuBLASLt
/// (`gemm.cpp`).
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
            Arg::from(alpha),
        ],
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

/// Embedded `scaled_add.py` Triton kernel (`target <- beta * target + alpha * source` in FP32).
pub(crate) const SCALED_ADD_SOURCE: Source = Source::Triton {
    files: &[hlse::kernel_file!(
        "scaled_add.py",
        "element/residual/scaled_add.py"
    )],
    module: "scaled_add",
    kernel: "_scaled_add_kernel",
};

/// Embedded `scaled_add.py`'s Euler step (`out <- sample + velocity * (sigma - sigma_next)` in
/// FP32, the two levels read on the device).
pub(crate) const EULER_STEP_SOURCE: Source = Source::Triton {
    files: &[hlse::kernel_file!(
        "scaled_add.py",
        "element/residual/scaled_add.py"
    )],
    module: "scaled_add",
    kernel: "_euler_step_kernel",
};

/// Shared rotary-factor Triton source files (`_rotary_factors_kernel` and `_rotary_factors_sectioned_kernel`).
pub(crate) const ROTARY_FACTORS_FILES: &[File] = &[hlse::kernel_file!(
    "rotary_factors.py",
    "sequence/rope/rotary_factors.py"
)];

/// Single-axis rotary factors Triton kernel (`_rotary_factors_kernel`).
pub(crate) const ROTARY_FACTORS_SOURCE: Source = Source::Triton {
    files: ROTARY_FACTORS_FILES,
    module: "rotary_factors",
    kernel: "_rotary_factors_kernel",
};

/// Multi-axis sectioned rotary factors Triton kernel (`_rotary_factors_sectioned_kernel`).
pub(crate) const ROTARY_FACTORS_SECTIONED_SOURCE: Source = Source::Triton {
    files: ROTARY_FACTORS_FILES,
    module: "rotary_factors",
    kernel: "_rotary_factors_sectioned_kernel",
};

/// Updates `target <- beta * target + alpha * source` in FP32 via `scaled_add.py._scaled_add_kernel`.
pub(crate) fn launch_scaled_add(
    target: &mut Tensor,
    source: &Tensor,
    alpha: f32,
    beta: f32,
) -> Result<()> {
    const BLOCK: usize = 1024;
    let count = numel(&target.shape());
    if count == 0 {
        return Ok(());
    }
    let constants: [Constant; 7] = [
        ("target_ptr", ptr_unaligned(target.dtype())),
        ("source_ptr", ptr_unaligned(source.dtype())),
        ("alpha", F32_ARG),
        ("beta", F32_ARG),
        ("elements", I64_ARG),
        ("BLOCK", Value::from(BLOCK)),
        ("num_warps", Value::Integer(8)),
    ];
    let program = compute::module(SCALED_ADD_SOURCE, &constants)?;
    compute::launch(
        &program,
        Grid::linear(count.div_ceil(BLOCK)),
        &mut [
            Arg::Write(target),
            Arg::Read(source),
            Arg::from(alpha),
            Arg::from(beta),
            Arg::from(count),
        ],
    )
}

/// Sets every element of `out` to `value`, through the `fill` primitive; an empty tensor holds
/// nothing to set.
pub(crate) fn fill(out: &mut Tensor, value: f32) -> Result<()> {
    if numel(&out.shape()) == 0 {
        return Ok(());
    }
    let bits = out.dtype().bits(f64::from(value));
    kernel::call::<Fill>(FillArgs {
        destination: out,
        bits,
    })
}

/// Copies `src` into `dst` through the `copy_strided` primitive; an empty tensor holds nothing to
/// copy.
pub(crate) fn copy(src: &Tensor, dst: &mut Tensor) -> Result<()> {
    if numel(&dst.shape()) == 0 {
        return Ok(());
    }
    kernel::call::<CopyStrided>(CopyStridedArgs {
        source: src,
        destination: dst,
    })
}
