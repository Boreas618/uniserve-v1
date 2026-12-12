//! Shared Triton/CUDA source descriptors, type helpers, strided traversal helpers, and shape
//! arithmetic for built-in kernels compiled into `hlse-builtins`.

use hlse::compute::{Arg, Constant, File, Grid, Source, Value};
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

/// Embedded `scaled_add.py` Triton kernel (`target <- beta * target + alpha * source` in FP32).
const SCALED_ADD_SOURCE: Source = Source::Triton {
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
const ROTARY_FACTORS_FILES: &[File] = &[hlse::kernel_file!(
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

/// Whether the current device meets compute capability `(major, minor)`.
///
/// Returns `false` when the host serves no GPU and therefore reports no device properties (for
/// example, meta-device unit tests), so optional SM90+/SM100 fast paths fall back to portable
/// kernels instead of failing on `CUDA_ERROR_NO_DEVICE`.
pub(crate) fn capability_at_least(major: u32, minor: u32) -> bool {
    compute::properties().is_ok_and(|properties| properties.capability >= (major, minor))
}

/// The compute capability major of the current device, or `None` when the host serves no GPU and
/// therefore reports no device properties (for example, a model's shape probe onto the meta
/// device in a process without a GPU).
///
/// Every tactic these kernels select by the major (trtllm-gen's kernels, the SM90+ fused writes)
/// is an optional fast path, so a caller treats `None` as a device below every such gate and
/// takes the portable kernels, as [`capability_at_least`] answers `false`.
pub(crate) fn capability_major() -> Option<u32> {
    compute::properties()
        .ok()
        .map(|properties| properties.capability.0)
}

/// Streaming multiprocessor count of the current device, clamped to at least 1.
pub(crate) fn multiprocessors() -> Result<usize> {
    Ok(usize::try_from(compute::properties()?.multiprocessors)
        .unwrap_or(1)
        .max(1))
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
