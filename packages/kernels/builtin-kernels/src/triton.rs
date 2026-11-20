//! Shared Triton/CUDA source descriptors, type helpers, strided traversal helpers, and shape
//! arithmetic for built-in kernels compiled into `uniserve-builtins`.

use uniserve::compute::{Arg, Constant, File, Grid, Source, Value};
use uniserve::tensor::{DType, Tensor};
use uniserve::{Error, Result, abi, compute};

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

pub(crate) const U32_PTR: Value = Value::Type {
    name: "*u32",
    aligned: true,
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

/// Maximum strided traversal rank (`s0..s5`, `d1..d5`) matching `uniserve_kernels.strided`.
pub(crate) const STRIDED_SLOTS: usize = 6;

/// Default elements per block for strided elementwise/copy/fill/index Triton programs.
pub(crate) const STRIDED_BLOCK: usize = 1024;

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
        DType::U8 => "*u8",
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

/// Returns strided primitive pointer type: FP8 travels as raw `u8` bytes without rounding.
pub(crate) const fn strided_pointer(dtype: DType) -> Value {
    let name = match dtype {
        DType::Fp8 => "*u8",
        other => ptr_name(other),
    };
    Value::Type {
        name,
        aligned: false,
    }
}

/// Computing type of a strided elementwise kernel (`COMPUTE` constant).
pub(crate) const fn strided_compute(dtype: DType) -> &'static str {
    match dtype {
        DType::Bf16 | DType::F16 | DType::F32 => "fp32",
        _ => "int",
    }
}

/// Accumulator type of `reduce.py` (`ACCUMULATE` constant).
pub(crate) const fn strided_accumulate(dtype: DType) -> &'static str {
    match dtype {
        DType::Bf16 | DType::F16 | DType::F32 => "fp32",
        _ => "i64",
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

/// Warp count matching `crates/kernels` row programs: 8 from tile 2048 up, 4 below.
pub(crate) const fn row_warps(tile: usize) -> i64 {
    if tile >= 2048 { 8 } else { 4 }
}

/// Appends `i64` word constants for each parameter name in `names`.
pub(crate) fn strided_words(names: &[&'static str]) -> Vec<Constant> {
    names.iter().map(|&name| (name, I64_ARG)).collect()
}

/// Standard traversal constants for strided kernels (`RANK`, `BLOCK`, `PDL`, `num_warps`).
pub(crate) fn strided_traversal(rank: usize) -> [Constant; 4] {
    [
        ("RANK", Value::from(rank.max(1))),
        ("BLOCK", Value::from(STRIDED_BLOCK)),
        ("PDL", Value::Bool(false)),
        ("num_warps", Value::Integer(4)),
    ]
}

/// Right-aligned `d1..d5` extent words for `shape` (rank <= 6), leading slots filled with 1.
pub(crate) fn strided_extents(shape: &[usize]) -> Result<[usize; STRIDED_SLOTS - 1]> {
    if shape.len() > STRIDED_SLOTS {
        return Err(Error::new(format!(
            "strided kernel supports rank <= {STRIDED_SLOTS}, got shape {shape:?}"
        )));
    }
    let mut words = [1usize; STRIDED_SLOTS - 1];
    let offset = STRIDED_SLOTS - shape.len();
    for (axis, &dim) in shape.iter().enumerate() {
        let slot = offset + axis;
        if slot > 0 {
            words[slot - 1] = dim;
        }
    }
    Ok(words)
}

/// Right-aligned `s0..s5` stride words for `strides` (rank <= 6), leading slots filled with 0.
pub(crate) fn strided_strides(strides: &[usize]) -> Result<[usize; STRIDED_SLOTS]> {
    if strides.len() > STRIDED_SLOTS {
        return Err(Error::new(format!(
            "strided kernel supports rank <= {STRIDED_SLOTS}, got {} axes",
            strides.len()
        )));
    }
    let mut words = [0usize; STRIDED_SLOTS];
    let offset = STRIDED_SLOTS - strides.len();
    for (axis, &stride) in strides.iter().enumerate() {
        words[offset + axis] = stride;
    }
    Ok(words)
}

/// Broadcasts `in_shape`/`in_strides` onto `out_shape`, setting stride 0 on repeated axes.
pub(crate) fn broadcast_strides(
    in_shape: &[usize],
    in_strides: &[usize],
    out_shape: &[usize],
) -> Vec<usize> {
    let mut out = vec![0usize; out_shape.len()];
    let pad = out_shape.len().saturating_sub(in_shape.len());
    for (i, (&dim, &stride)) in in_shape.iter().zip(in_strides).enumerate() {
        if dim == out_shape[pad + i] && dim > 1 {
            out[pad + i] = stride;
        }
    }
    out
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

/// Native C ABI element-type code matching `ops::abi::ElementType` (`uniserve_abi.h`).
pub(crate) const fn native_dtype_code(dtype: DType) -> usize {
    match dtype {
        DType::U8 => 0,
        DType::I32 => 1,
        DType::I64 => 2,
        DType::F16 => 3,
        DType::Bf16 => 4,
        DType::F32 => 5,
        DType::Fp8 => 6,
        DType::U32 => 9,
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
    }
}

/// Returns the cuBLASLt CUDA data type constant string for `dtype`.
pub(crate) fn cublas_type(dtype: DType) -> Result<&'static str> {
    match dtype {
        DType::Bf16 => Ok("CUDA_R_16BF"),
        DType::F16 => Ok("CUDA_R_16F"),
        DType::F32 => Ok("CUDA_R_32F"),
        other => Err(Error::new(format!(
            "gemm supports bf16, f16, or f32, not {}",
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

/// Computes NumPy broadcast shape of `left` and `right`.
pub(crate) fn broadcast_shape(left: &[usize], right: &[usize]) -> Result<Vec<usize>> {
    let rank = left.len().max(right.len());
    let mut out = Vec::with_capacity(rank);
    for i in 0..rank {
        let l = left
            .len()
            .checked_sub(rank - i)
            .map_or(1, |idx| left[idx]);
        let r = right
            .len()
            .checked_sub(rank - i)
            .map_or(1, |idx| right[idx]);
        if l == r || l == 1 || r == 1 {
            out.push(l.max(r));
        } else {
            return Err(Error::new(format!(
                "cannot broadcast shapes {left:?} and {right:?}"
            )));
        }
    }
    Ok(out)
}

/// Product of all extents in `shape`.
pub(crate) fn numel(shape: &[usize]) -> usize {
    shape.iter().product()
}

/// Product of all extents before the last axis.
pub(crate) fn rows(shape: &[usize]) -> usize {
    shape.split_last().map_or(1, |(_, init)| init.iter().product())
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
        File {
            path: "build.py",
            text: include_str!("../../../../backends/kernels/src/gemm/build.py"),
        },
        File {
            path: "gemm.cpp",
            text: include_str!("../../../../backends/kernels/src/gemm/gemm.cpp"),
        },
    ],
    module: "build",
};

/// Launches cuBLASLt dense GEMM (`out = input @ weight^T (+ bias)`) via unified positional
/// `compute::launch` over `.so`.
pub(crate) fn launch_gemm(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    out: &mut Tensor,
    kxn: bool,
    alpha: f32,
) -> Result<()> {
    let m = rows(&input.shape());
    let k = input.width();
    let n = if kxn { weight.width() } else { rows(&weight.shape()) };
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }

    let in_ty = cublas_type(input.dtype())?;
    let w_ty = cublas_type(weight.dtype())?;
    let out_ty = cublas_type(out.dtype())?;
    let constants: [Constant; 6] = [
        ("UNISERVE_INPUT_TYPE", Value::Text(in_ty)),
        ("UNISERVE_WEIGHT_TYPE", Value::Text(w_ty)),
        ("UNISERVE_ACCUMULATE_TYPE", Value::Text("CUBLAS_COMPUTE_32F")),
        ("UNISERVE_OUTPUT_TYPE", Value::Text(out_ty)),
        ("UNISERVE_KXN", Value::Bool(kxn)),
        ("UNISERVE_BIAS", Value::Bool(bias.is_some())),
    ];
    let program = compute::module(GEMM_SOURCE, &constants)?;
    let in_stride = row_stride(input);
    let w_stride = row_stride(weight);
    let out_stride = row_stride(out);
    match bias {
        Some(bias_tensor) => compute::launch(
            &program,
            Grid::linear(1),
            &mut [
                Arg::Write(out),
                Arg::Read(input),
                Arg::Read(weight),
                Arg::Read(bias_tensor),
                Arg::Integer(m),
                Arg::Integer(n),
                Arg::Integer(k),
                Arg::Integer(in_stride),
                Arg::Integer(w_stride),
                Arg::Integer(out_stride),
                Arg::Float(alpha),
            ],
        ),
        None => compute::launch(
            &program,
            Grid::linear(1),
            &mut [
                Arg::Write(out),
                Arg::Read(input),
                Arg::Read(weight),
                Arg::Integer(0),
                Arg::Integer(m),
                Arg::Integer(n),
                Arg::Integer(k),
                Arg::Integer(in_stride),
                Arg::Integer(w_stride),
                Arg::Integer(out_stride),
                Arg::Float(alpha),
            ],
        ),
    }
}

/// Embedded `scaled_add.py` Triton kernel (`target <- beta * target + alpha * source` in FP32).
pub(crate) const SCALED_ADD_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "scaled_add.py",
        text: include_str!("../../../../backends/kernels/src/element/residual/scaled_add.py"),
    }],
    module: "scaled_add",
    kernel: "_scaled_add_kernel",
};

/// Shared rotary-factor Triton source files (`_rotary_factors_kernel` and `_rotary_factors_sectioned_kernel`).
pub(crate) const ROTARY_FACTORS_FILES: &[File] = &[File {
    path: "rotary_factors.py",
    text: include_str!("../../../../backends/kernels/src/sequence/rope/rotary_factors.py"),
}];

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
            Arg::Float(alpha),
            Arg::Float(beta),
            Arg::Integer(count),
        ],
    )
}

/// Embedded `fill.py` Triton kernel used by `Zeros` and fill utilities.
pub(crate) const FILL_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "fill.py",
        text: include_str!("../../../../backends/kernels/src/element/fill/fill.py"),
    }],
    module: "fill",
    kernel: "_fill_kernel",
};

/// Embedded `copy_strided.py` Triton kernel for contiguous copies and concatenation slices.
pub(crate) const COPY_STRIDED_SOURCE: Source = Source::Triton {
    files: &[File {
        path: "copy_strided.py",
        text: include_str!("../../../../backends/kernels/src/sequence/copy_strided/copy_strided.py"),
    }],
    module: "copy_strided",
    kernel: "_copy_strided_kernel",
};

/// Bit representation of `value` in `dtype` as an unsigned integer word for `fill.py`.
fn fill_bits(dtype: DType, value: f32) -> (usize, &'static str, usize) {
    match dtype {
        DType::U8 | DType::Fp8 => ((value as u8) as usize, "u8", 8),
        DType::Bf16 => ((value.to_bits() >> 16) as u16 as usize, "u16", 16),
        DType::F16 => (f32_to_f16_bits(value) as usize, "u16", 16),
        DType::F32 => (value.to_bits() as usize, "u32", 32),
        DType::I32 => ((value as i32) as u32 as usize, "u32", 32),
        DType::U32 => ((value as u32) as usize, "u32", 32),
        DType::I64 => ((value as i64) as usize, "u64", 64),
    }
}

fn f32_to_f16_bits(value: f32) -> u16 {
    if value == 0.0 {
        return if value.is_sign_negative() { 0x8000 } else { 0 };
    }
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let frac = bits & 0x7fffff;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7c00
    } else {
        sign | ((exp as u16) << 10) | ((frac >> 13) as u16)
    }
}

/// Fills `out` with scalar `value` via Triton `fill.py._fill_kernel`.
pub(crate) fn launch_fill(out: &mut Tensor, value: f32) -> Result<()> {
    let shape = out.shape();
    let count = numel(&shape);
    if count == 0 {
        return Ok(());
    }
    let dtype = out.dtype();
    let (bits, bits_ty, width) = fill_bits(dtype, value);
    let strides = out.strides();
    let rank = shape.len().max(1);
    let extents = strided_extents(&shape)?;
    let dst_strides = strided_strides(&strides)?;

    let mut constants: Vec<Constant> = vec![
        ("destination", strided_pointer(dtype)),
        (
            "bits",
            Value::Type {
                name: bits_ty,
                aligned: false,
            },
        ),
        ("WIDTH", Value::from(width)),
    ];
    constants.extend(strided_words(&[
        "elements", "d1", "d2", "d3", "d4", "d5", "t0", "t1", "t2", "t3", "t4", "t5",
    ]));
    constants.extend(strided_traversal(rank));

    let program = compute::module(FILL_SOURCE, &constants)?;
    let mut args = Vec::with_capacity(14);
    args.push(Arg::Write(out));
    args.push(Arg::Integer(count));
    for d in extents {
        args.push(Arg::Integer(d));
    }
    for t in dst_strides {
        args.push(Arg::Integer(t));
    }
    args.push(Arg::Integer(bits));
    compute::launch(
        &program,
        Grid::linear(count.div_ceil(STRIDED_BLOCK)),
        &mut args,
    )
}

/// Copies strided `src` into `dst` (same shape and dtype) via `copy_strided.py._copy_strided_kernel`.
pub(crate) fn launch_copy_strided(src: &Tensor, dst: &mut Tensor) -> Result<()> {
    let shape = dst.shape();
    let count = numel(&shape);
    if count == 0 {
        return Ok(());
    }
    let dtype = src.dtype();
    let src_strides_vec = src.strides();
    let dst_strides_vec = dst.strides();
    let rank = shape.len().max(1);
    let extents = strided_extents(&shape)?;
    let s_strides = strided_strides(&src_strides_vec)?;
    let t_strides = strided_strides(&dst_strides_vec)?;

    let mut constants: Vec<Constant> = vec![
        ("source", strided_pointer(dtype)),
        ("destination", strided_pointer(dtype)),
    ];
    constants.extend(strided_words(&[
        "elements", "d1", "d2", "d3", "d4", "d5", "s0", "s1", "s2", "s3", "s4", "s5", "t0", "t1",
        "t2", "t3", "t4", "t5",
    ]));
    constants.extend(strided_traversal(rank));

    let program = compute::module(COPY_STRIDED_SOURCE, &constants)?;
    let mut args = Vec::with_capacity(20);
    args.push(Arg::Read(src));
    args.push(Arg::Write(dst));
    args.push(Arg::Integer(count));
    for d in extents {
        args.push(Arg::Integer(d));
    }
    for s in s_strides {
        args.push(Arg::Integer(s));
    }
    for t in t_strides {
        args.push(Arg::Integer(t));
    }
    compute::launch(
        &program,
        Grid::linear(count.div_ceil(STRIDED_BLOCK)),
        &mut args,
    )
}
