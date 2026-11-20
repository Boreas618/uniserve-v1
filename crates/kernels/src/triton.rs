//! How a Triton kernel's constants spell what a launch passes it.

use ops::compute::Value;
use tensor::DType;

/// The launch type of a pointer to elements of `dtype`, as a module's signature spells it
/// (Triton's names), aligned when the operand starts on a sixteen-byte bound and its rows are a
/// multiple of sixteen bytes apart.
pub(crate) fn pointer(dtype: DType, aligned: bool) -> Value {
    let name = format!("*{}", element(dtype));
    if aligned {
        Value::aligned(name)
    } else {
        Value::of(name)
    }
}

/// An `i32` extent, aligned when it is a multiple of sixteen: Triton then specializes the
/// kernel on that divisibility.
pub(crate) fn extent(value: u64) -> Value {
    if value.is_multiple_of(16) {
        Value::aligned("i32")
    } else {
        Value::of("i32")
    }
}

/// Triton's name of an element type.
pub(crate) fn element(dtype: DType) -> &'static str {
    match dtype {
        DType::F16 => "fp16",
        DType::BF16 => "bf16",
        DType::F32 => "fp32",
        DType::F64 => "fp64",
        DType::F8E4M3 => "fp8e4nv",
        DType::U8 => "u8",
        DType::U32 => "u32",
        DType::I16 => "i16",
        DType::I32 => "i32",
        DType::I64 => "i64",
        other => other.as_str(),
    }
}

/// The Triton type of `dtype` as a compile-time parameter takes it (a kernel's `tl.constexpr`
/// element type), by the name `tl.dtype` reads.
pub(crate) fn language(dtype: DType) -> Value {
    Value::of(match dtype {
        DType::I32 => "int32",
        DType::I64 => "int64",
        DType::I16 => "int16",
        DType::U8 => "uint8",
        DType::U32 => "uint32",
        other => element(other),
    })
}

/// The row tile one program loads: the whole row, rounded up to a power of two.
pub(crate) fn row_tile(columns: u64) -> u64 {
    columns.max(1).next_power_of_two()
}
