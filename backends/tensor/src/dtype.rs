//! Types for elements that can be stored and manipulated using tensors.
#![allow(clippy::redundant_closure_call)]

/// The different types of elements allowed in tensors.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum DType {
    // Unsigned 8 bits integer.
    U8,
    /// Signed 8-bit integer. A checkpoint states packed values in it (DeepSeek-V4.1's FP4 expert
    /// weights, two E2M1 values to a byte, as `quantization_config.expert_dtype` declares); the
    /// CPU backend holds its bytes and computes nothing on it.
    I8,
    // Unsigned 32 bits integer.
    U32,
    // Signed 16 bits integer.
    I16,
    // Signed 32 bits integer.
    I32,
    // Signed 64 bits integer.
    I64,
    // Brain floating-point using half precision (16 bits).
    BF16,
    // Floating-point using half precision (16 bits).
    F16,
    // Floating-point using single precision (32 bits).
    F32,
    // Floating-point using double precision (64 bits).
    F64,
    // 8-bit floating point with 4-bit exponent and 3-bit mantissa.
    F8E4M3,
    /// 4-bit floating point with 2-bit exponent and 1-bit mantissa (FP4 E2M1), two elements to a
    /// byte; an odd count leaves half of the last byte unused.
    ///
    /// A tensor of it holds its packed bytes as they were built ([`crate::Tensor::from_raw_buffer`])
    /// and moves them between devices whole. No host element type holds one element, so the CPU
    /// backend computes nothing on it and addresses no single element.
    F4,
    /// 8-bit unsigned power-of-two scale (OCP MX E8M0: eight exponent bits of bias 127, no sign
    /// or mantissa; `0xff` is NaN), one to a block of an MX-quantized tensor. The CPU backend
    /// holds its bytes and computes nothing on it.
    F8E8M0,
}

#[derive(Debug, PartialEq, Eq)]
pub struct DTypeParseError(String);

impl std::fmt::Display for DTypeParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "cannot parse '{}' as a dtype", self.0)
    }
}

impl std::error::Error for DTypeParseError {}

impl std::str::FromStr for DType {
    type Err = DTypeParseError;
    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s {
            "u8" => Ok(Self::U8),
            "i8" => Ok(Self::I8),
            "u32" => Ok(Self::U32),
            "i16" => Ok(Self::I16),
            "i32" => Ok(Self::I32),
            "i64" => Ok(Self::I64),
            "bf16" => Ok(Self::BF16),
            "f16" => Ok(Self::F16),
            "f32" => Ok(Self::F32),
            "f64" => Ok(Self::F64),
            "f8e4m3" => Ok(Self::F8E4M3),
            "f4" => Ok(Self::F4),
            "f8e8m0" => Ok(Self::F8E8M0),
            _ => Err(DTypeParseError(s.to_string())),
        }
    }
}

impl DType {
    /// String representation for dtypes.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::U8 => "u8",
            Self::I8 => "i8",
            Self::U32 => "u32",
            Self::I16 => "i16",
            Self::I32 => "i32",
            Self::I64 => "i64",
            Self::BF16 => "bf16",
            Self::F16 => "f16",
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::F8E4M3 => "f8e4m3",
            Self::F4 => "f4",
            Self::F8E8M0 => "f8e8m0",
        }
    }

    /// The bytes one element occupies: 1 for `U8`, 4 for `F32`. `None` for `F4`, two of whose
    /// elements share a byte ([`DType::storage_bytes`]).
    pub fn size_in_bytes(&self) -> Option<usize> {
        match self {
            Self::U8 | Self::I8 | Self::F8E8M0 => Some(1),
            Self::U32 => Some(4),
            Self::I16 => Some(2),
            Self::I32 => Some(4),
            Self::I64 => Some(8),
            Self::BF16 => Some(2),
            Self::F16 => Some(2),
            Self::F32 => Some(4),
            Self::F64 => Some(8),
            Self::F8E4M3 => Some(1),
            Self::F4 => None,
        }
    }

    /// The bytes `elements` contiguous elements occupy: whole elements times their size, and
    /// for `F4` one byte per two elements, rounded up. `None` when the count exceeds `usize`.
    pub fn storage_bytes(&self, elements: usize) -> Option<usize> {
        match self.size_in_bytes() {
            Some(size) => elements.checked_mul(size),
            // F4 is the one element type narrower than a byte.
            None => Some(elements.div_ceil(2)),
        }
    }

    pub fn is_int(&self) -> bool {
        match self {
            Self::U8 | Self::I8 | Self::U32 | Self::I16 | Self::I32 | Self::I64 => true,
            Self::BF16
            | Self::F16
            | Self::F32
            | Self::F64
            | Self::F8E4M3
            | Self::F4
            | Self::F8E8M0 => false,
        }
    }

    pub fn is_float(&self) -> bool {
        match self {
            Self::U8 | Self::I8 | Self::U32 | Self::I16 | Self::I32 | Self::I64 => false,
            Self::BF16
            | Self::F16
            | Self::F32
            | Self::F64
            | Self::F8E4M3
            | Self::F4
            | Self::F8E8M0 => true,
        }
    }
}

/// Where a device is: the host, or a backend's kind and ordinal, such as `("cuda", 0)`.
///
/// Several [`crate::Device`] values can have the same location.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum DeviceLocation {
    Cpu,
    Backend { kind: &'static str, ordinal: usize },
}

/// Crate-internal sealing trait for [`crate::layout::Context`].
pub(crate) trait Sealed {}
