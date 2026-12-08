//! Scalar enum and host element type traits.

use crate::cpu_backend::CpuStorage;
use crate::dtype::DType;
use crate::error::{Error, Result};
use float8::F8E4M3 as f8e4m3;
use half::{bf16, f16, slice::HalfFloatSliceExt, vec::HalfFloatVecExt};

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Scalar {
    U8(u8),
    U32(u32),
    I16(i16),
    I32(i32),
    I64(i64),
    BF16(bf16),
    F16(f16),
    F32(f32),
    F64(f64),
    F8E4M3(f8e4m3),
}

impl<T: WithDType> From<T> for Scalar {
    fn from(value: T) -> Self {
        value.to_scalar()
    }
}

impl Scalar {
    /// The zero of `dtype`.
    ///
    /// # Errors
    ///
    /// For `F4`, `I8` and `F8E8M0`, which no scalar holds.
    pub fn zero(dtype: DType) -> Result<Self> {
        Ok(match dtype {
            DType::U8 => Scalar::U8(0),
            DType::U32 => Scalar::U32(0),
            DType::I16 => Scalar::I16(0),
            DType::I32 => Scalar::I32(0),
            DType::I64 => Scalar::I64(0),
            DType::BF16 => Scalar::BF16(bf16::ZERO),
            DType::F16 => Scalar::F16(f16::ZERO),
            DType::F32 => Scalar::F32(0.0),
            DType::F64 => Scalar::F64(0.0),
            DType::F8E4M3 => Scalar::F8E4M3(f8e4m3::ZERO),
            // No scalar holds an F4, I8 or E8M0 element.
            DType::F4 | DType::I8 | DType::F8E8M0 => {
                return Err(Error::UnsupportedDTypeForOp(dtype, "scalar").bt());
            }
        })
    }

    /// The one of `dtype`.
    ///
    /// # Errors
    ///
    /// For `F4`, `I8` and `F8E8M0`, which no scalar holds.
    pub fn one(dtype: DType) -> Result<Self> {
        Ok(match dtype {
            DType::U8 => Scalar::U8(1),
            DType::U32 => Scalar::U32(1),
            DType::I16 => Scalar::I16(1),
            DType::I32 => Scalar::I32(1),
            DType::I64 => Scalar::I64(1),
            DType::BF16 => Scalar::BF16(bf16::ONE),
            DType::F16 => Scalar::F16(f16::ONE),
            DType::F32 => Scalar::F32(1.0),
            DType::F64 => Scalar::F64(1.0),
            DType::F8E4M3 => Scalar::F8E4M3(f8e4m3::ONE),
            // No scalar holds an F4, I8 or E8M0 element.
            DType::F4 | DType::I8 | DType::F8E8M0 => {
                return Err(Error::UnsupportedDTypeForOp(dtype, "scalar").bt());
            }
        })
    }

    pub fn dtype(&self) -> DType {
        match self {
            Scalar::U8(_) => DType::U8,
            Scalar::U32(_) => DType::U32,
            Scalar::I16(_) => DType::I16,
            Scalar::I32(_) => DType::I32,
            Scalar::I64(_) => DType::I64,
            Scalar::BF16(_) => DType::BF16,
            Scalar::F16(_) => DType::F16,
            Scalar::F32(_) => DType::F32,
            Scalar::F64(_) => DType::F64,
            Scalar::F8E4M3(_) => DType::F8E4M3,
        }
    }
}

pub trait WithDType:
    Sized
    + Copy
    + num_traits::NumAssign
    + std::cmp::PartialOrd
    + std::fmt::Display
    + 'static
    + Send
    + Sync
{
    const DTYPE: DType;

    fn from_f64(v: f64) -> Self;
    fn to_f64(self) -> f64;
    fn to_scalar(self) -> Scalar;

    /// Wraps an owned element buffer as [`CpuStorage`].
    fn into_cpu_storage(data: Vec<Self>) -> CpuStorage;

    /// Borrows `storage` as a slice of `Self`, returning `UnexpectedDType` on mismatch.
    fn cpu_storage_slice(storage: &CpuStorage) -> Result<&[Self]>;

    /// Widens a 16-bit float slice to `f32` for exact accumulation; `None` for other types.
    fn widen_f32(_slice: &[Self]) -> Option<Vec<f32>> {
        None
    }

    /// Rounds an `f32` accumulation buffer back into a 16-bit float slice; `None` for other types.
    fn narrow_f32(_slice: &[f32]) -> Option<Vec<Self>> {
        None
    }
}

macro_rules! with_dtype {
    ($ty:ty, $dtype:ident, |$fv:ident| $from_f64:expr, |$tv:ident| $to_f64:expr) => {
        impl WithDType for $ty {
            const DTYPE: DType = DType::$dtype;

            fn from_f64($fv: f64) -> Self {
                $from_f64
            }

            fn to_f64(self) -> f64 {
                let $tv = self;
                $to_f64
            }

            fn to_scalar(self) -> Scalar {
                Scalar::$dtype(self)
            }

            fn into_cpu_storage(data: Vec<Self>) -> CpuStorage {
                CpuStorage::$dtype(data)
            }

            fn cpu_storage_slice(storage: &CpuStorage) -> Result<&[Self]> {
                match storage {
                    CpuStorage::$dtype(slice) => Ok(slice),
                    other => Err(Error::UnexpectedDType {
                        expected: Self::DTYPE,
                        got: other.dtype(),
                        msg: "unexpected dtype",
                    }
                    .bt()),
                }
            }
        }
    };
}

with_dtype!(u8, U8, |v| v as u8, |v| v as f64);
with_dtype!(u32, U32, |v| v as u32, |v| v as f64);
with_dtype!(i16, I16, |v| v as i16, |v| v as f64);
with_dtype!(i32, I32, |v| v as i32, |v| v as f64);
with_dtype!(i64, I64, |v| v as i64, |v| v as f64);
impl WithDType for f16 {
    const DTYPE: DType = DType::F16;
    fn from_f64(v: f64) -> Self {
        f16::from_f64(v)
    }
    fn to_f64(self) -> f64 {
        f16::to_f64(self)
    }
    fn to_scalar(self) -> Scalar {
        Scalar::F16(self)
    }
    fn into_cpu_storage(data: Vec<Self>) -> CpuStorage {
        CpuStorage::F16(data)
    }
    fn cpu_storage_slice(storage: &CpuStorage) -> Result<&[Self]> {
        match storage {
            CpuStorage::F16(slice) => Ok(slice),
            other => Err(Error::UnexpectedDType {
                expected: Self::DTYPE,
                got: other.dtype(),
                msg: "unexpected dtype",
            }
            .bt()),
        }
    }
    fn widen_f32(slice: &[Self]) -> Option<Vec<f32>> {
        Some(slice.to_f32_vec())
    }
    fn narrow_f32(slice: &[f32]) -> Option<Vec<Self>> {
        Some(Vec::from_f32_slice(slice))
    }
}
impl WithDType for bf16 {
    const DTYPE: DType = DType::BF16;
    fn from_f64(v: f64) -> Self {
        bf16::from_f64(v)
    }
    fn to_f64(self) -> f64 {
        bf16::to_f64(self)
    }
    fn to_scalar(self) -> Scalar {
        Scalar::BF16(self)
    }
    fn into_cpu_storage(data: Vec<Self>) -> CpuStorage {
        CpuStorage::BF16(data)
    }
    fn cpu_storage_slice(storage: &CpuStorage) -> Result<&[Self]> {
        match storage {
            CpuStorage::BF16(slice) => Ok(slice),
            other => Err(Error::UnexpectedDType {
                expected: Self::DTYPE,
                got: other.dtype(),
                msg: "unexpected dtype",
            }
            .bt()),
        }
    }
    fn widen_f32(slice: &[Self]) -> Option<Vec<f32>> {
        Some(slice.to_f32_vec())
    }
    fn narrow_f32(slice: &[f32]) -> Option<Vec<Self>> {
        Some(Vec::from_f32_slice(slice))
    }
}
with_dtype!(f32, F32, |v| v as f32, |v| v as f64);
with_dtype!(f64, F64, |v| v, |v| v);
with_dtype!(f8e4m3, F8E4M3, |v| f8e4m3::from_f64(v), |v| f8e4m3::to_f64(
    &v
));

pub trait IntDType: WithDType + num_traits::Bounded {
    fn is_true(&self) -> bool;
    fn as_usize(&self) -> usize;
}

impl IntDType for i64 {
    fn is_true(&self) -> bool {
        *self != 0
    }
    fn as_usize(&self) -> usize {
        *self as usize
    }
}

impl IntDType for u32 {
    fn is_true(&self) -> bool {
        *self != 0
    }
    fn as_usize(&self) -> usize {
        *self as usize
    }
}

impl IntDType for u8 {
    fn is_true(&self) -> bool {
        *self != 0
    }
    fn as_usize(&self) -> usize {
        *self as usize
    }
}

impl IntDType for i16 {
    fn is_true(&self) -> bool {
        *self != 0
    }
    fn as_usize(&self) -> usize {
        *self as usize
    }
}

impl IntDType for i32 {
    fn is_true(&self) -> bool {
        *self != 0
    }
    fn as_usize(&self) -> usize {
        *self as usize
    }
}

pub use crate::tensor::{TensorOrScalar, TensorScalar};
