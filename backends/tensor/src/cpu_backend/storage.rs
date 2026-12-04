//! The CPU backend: host storage and the primitives tensor operations are built from.

use crate::op::{self, BinaryOp, BinaryOpT, CmpOp, IntUnaryOpT, ReduceOp, UnaryOp, UnaryOpT};
use crate::{DType, Error, Layout, Result, Shape, WithDType};
use float8::F8E4M3;
use half::{bf16, f16};

use super::conv2d::Conv2D;
use super::executor::CpuExecutor;
use super::kernels::{
    Add, Affine, ArgSort, AvgPool2D, Cmp, Col2Im1D, ConvTranspose1D, ConvTranspose2D, Gather,
    Im2Col1D, IndexAdd, IndexSelect, MatMul, MaxPool2D, ReduceIndex, ReduceSum, Scatter, Set,
    UpsampleBilinear2D, UpsampleNearest1D, UpsampleNearest2D, WCond, copy_strided_src_, copy2d_,
};
use super::utils::{
    Map1, Map2, Map2InPlace, Map2U8, binary_map, binary_map_vec, binary_map_vec_par, unary_map,
    unary_map_vec_par,
};

// TODO: Maybe we should not implement [Clone] here and instead have an explicit allocator +
// intercept the oom errors to avoid panicking and provide a proper error.
#[derive(Debug, Clone)]
pub enum CpuStorage {
    U8(Vec<u8>),
    U32(Vec<u32>),
    I16(Vec<i16>),
    I32(Vec<i32>),
    I64(Vec<i64>),
    BF16(Vec<bf16>),
    F16(Vec<f16>),
    F32(Vec<f32>),
    F64(Vec<f64>),
    F8E4M3(Vec<F8E4M3>),
    /// FP4 (E2M1) elements as their packed bytes, two to a byte ([`DType::F4`]).
    F4(Vec<u8>),
    /// Signed 8-bit elements as their bytes ([`DType::I8`]): the host only moves them.
    I8(Vec<u8>),
    /// E8M0 scales as their bytes ([`DType::F8E8M0`]): the host only moves them.
    F8E8M0(Vec<u8>),
}

impl CpuStorage {
    /// A storage of the byte-element type `dtype` (`I8` or `F8E8M0`) holding `bytes`.
    pub(crate) fn bytes_of(dtype: DType, bytes: Vec<u8>) -> Self {
        match dtype {
            DType::I8 => Self::I8(bytes),
            DType::F8E8M0 => Self::F8E8M0(bytes),
            other => unreachable!("{other:?} is not a byte-element type"),
        }
    }

    pub(crate) fn packed_bytes(elements: usize) -> Result<usize> {
        DType::F4
            .storage_bytes(elements)
            .ok_or_else(|| Error::msg(format!("{elements} F4 elements exceed the address space")))
    }

    /// A storage of `shape.elem_count()` elements whose content is unspecified.
    ///
    /// # Safety
    ///
    /// The caller writes every element before it reads one.
    #[allow(clippy::uninit_vec)]
    pub(crate) unsafe fn alloc_uninit(shape: &Shape, dtype: DType) -> Result<Self> {
        // SAFETY: each vector's capacity is `elem_count` elements of a plain numeric type for which
        // any bits are a value; the caller writes every element before it reads one, as this
        // function requires.
        unsafe {
            let elem_count = shape.elem_count();
            // The code below is highly unsafe but hopefully not directly unsound as we only consider
            // types that are Copy, not Drop, and for which all bit patterns are proper values.
            // It's still pretty risky, see the following for more details:
            // https://github.com/rust-lang/rust-clippy/issues/4483
            let storage = match dtype {
                DType::U8 => {
                    let mut v = Vec::with_capacity(elem_count);
                    v.set_len(elem_count);
                    CpuStorage::U8(v)
                }
                DType::U32 => {
                    let mut v = Vec::with_capacity(elem_count);
                    v.set_len(elem_count);
                    CpuStorage::U32(v)
                }
                DType::I16 => {
                    let mut v = Vec::with_capacity(elem_count);
                    v.set_len(elem_count);
                    CpuStorage::I16(v)
                }
                DType::I32 => {
                    let mut v = Vec::with_capacity(elem_count);
                    v.set_len(elem_count);
                    CpuStorage::I32(v)
                }
                DType::I64 => {
                    let mut v = Vec::with_capacity(elem_count);
                    v.set_len(elem_count);
                    CpuStorage::I64(v)
                }
                DType::BF16 => {
                    let mut v = Vec::with_capacity(elem_count);
                    v.set_len(elem_count);
                    CpuStorage::BF16(v)
                }
                DType::F16 => {
                    let mut v = Vec::with_capacity(elem_count);
                    v.set_len(elem_count);
                    CpuStorage::F16(v)
                }
                DType::F32 => {
                    let mut v = Vec::with_capacity(elem_count);
                    v.set_len(elem_count);
                    CpuStorage::F32(v)
                }
                DType::F64 => {
                    let mut v = Vec::with_capacity(elem_count);
                    v.set_len(elem_count);
                    CpuStorage::F64(v)
                }
                DType::F8E4M3 => {
                    let mut v = Vec::with_capacity(elem_count);
                    v.set_len(elem_count);
                    CpuStorage::F8E4M3(v)
                }
                DType::F4 => CpuStorage::F4(vec![0u8; Self::packed_bytes(elem_count)?]),
                DType::I8 => CpuStorage::I8(vec![0u8; elem_count]),
                DType::F8E8M0 => CpuStorage::F8E8M0(vec![0u8; elem_count]),
            };
            Ok(storage)
        }
    }

    /// Converts a typed host vector into [`CpuStorage`] without requiring `WithDType` to know `CpuStorage`.
    pub(crate) fn from_vec<D: WithDType>(data: Vec<D>) -> Self {
        let mut slot = Some(data);
        let any: &mut dyn std::any::Any = &mut slot;
        macro_rules! take {
            ($ty:ty, $variant:ident) => {
                if let Some(v) = any.downcast_mut::<Option<Vec<$ty>>>() {
                    if let Some(v) = v.take() {
                        return Self::$variant(v);
                    }
                }
            };
        }
        take!(u8, U8);
        take!(u32, U32);
        take!(i16, I16);
        take!(i32, I32);
        take!(i64, I64);
        take!(f16, F16);
        take!(bf16, BF16);
        take!(f32, F32);
        take!(f64, F64);
        take!(F8E4M3, F8E4M3);
        unreachable!("unsupported WithDType: {:?}", D::DTYPE)
    }

    pub(crate) fn from_slice<D: WithDType>(data: &[D]) -> Self {
        Self::from_vec(data.to_vec())
    }

    pub(crate) fn as_slice_ref<D: WithDType>(&self) -> Result<&[D]> {
        let any: &dyn std::any::Any = match self {
            Self::U8(v) => v,
            Self::U32(v) => v,
            Self::I16(v) => v,
            Self::I32(v) => v,
            Self::I64(v) => v,
            Self::BF16(v) => v,
            Self::F16(v) => v,
            Self::F32(v) => v,
            Self::F64(v) => v,
            Self::F8E4M3(v) => v,
            Self::F4(_) | Self::I8(_) | Self::F8E8M0(_) => {
                return Err(Error::UnexpectedDType {
                    expected: D::DTYPE,
                    got: self.dtype(),
                    msg: "unexpected dtype",
                }
                .bt());
            }
        };
        any.downcast_ref::<Vec<D>>()
            .map(Vec::as_slice)
            .ok_or_else(|| {
                Error::UnexpectedDType {
                    expected: D::DTYPE,
                    got: self.dtype(),
                    msg: "unexpected dtype",
                }
                .bt()
            })
    }

    pub(crate) fn map1<M: Map1>(&self, op: &M, layout: &Layout) -> Result<Self> {
        match self {
            Self::U8(vs) => Ok(Self::U8(op.f(vs, layout)?)),
            Self::U32(vs) => Ok(Self::U32(op.f(vs, layout)?)),
            Self::I16(vs) => Ok(Self::I16(op.f(vs, layout)?)),
            Self::I32(vs) => Ok(Self::I32(op.f(vs, layout)?)),
            Self::I64(vs) => Ok(Self::I64(op.f(vs, layout)?)),
            Self::BF16(vs) => Ok(Self::BF16(op.f(vs, layout)?)),
            Self::F16(vs) => Ok(Self::F16(op.f(vs, layout)?)),
            Self::F32(vs) => Ok(Self::F32(op.f(vs, layout)?)),
            Self::F64(vs) => Ok(Self::F64(op.f(vs, layout)?)),
            Self::F8E4M3(vs) => Ok(Self::F8E4M3(op.f(vs, layout)?)),
            Self::F4(_) | Self::I8(_) | Self::F8E8M0(_) => {
                Err(Error::UnsupportedDTypeForOp(self.dtype(), "map1").bt())
            }
        }
    }

    pub(crate) fn map2<M: Map2>(
        &self,
        op: &M,
        l1: &Layout,
        rhs: &Self,
        l2: &Layout,
    ) -> Result<Self> {
        match (self, rhs) {
            (Self::U8(v1), Self::U8(v2)) => Ok(Self::U8(op.f(v1, l1, v2, l2)?)),
            (Self::U32(v1), Self::U32(v2)) => Ok(Self::U32(op.f(v1, l1, v2, l2)?)),
            (Self::I16(v1), Self::I16(v2)) => Ok(Self::I16(op.f(v1, l1, v2, l2)?)),
            (Self::I32(v1), Self::I32(v2)) => Ok(Self::I32(op.f(v1, l1, v2, l2)?)),
            (Self::I64(v1), Self::I64(v2)) => Ok(Self::I64(op.f(v1, l1, v2, l2)?)),
            (Self::BF16(v1), Self::BF16(v2)) => Ok(Self::BF16(op.f(v1, l1, v2, l2)?)),
            (Self::F16(v1), Self::F16(v2)) => Ok(Self::F16(op.f(v1, l1, v2, l2)?)),
            (Self::F32(v1), Self::F32(v2)) => Ok(Self::F32(op.f(v1, l1, v2, l2)?)),
            (Self::F64(v1), Self::F64(v2)) => Ok(Self::F64(op.f(v1, l1, v2, l2)?)),
            (Self::F8E4M3(v1), Self::F8E4M3(v2)) => Ok(Self::F8E4M3(op.f(v1, l1, v2, l2)?)),
            _ => Err(Error::DTypeMismatchBinaryOp {
                lhs: self.dtype(),
                rhs: rhs.dtype(),
                op: M::OP,
            }
            .bt()),
        }
    }

    pub(crate) fn map2_in_place<M: Map2InPlace>(
        &mut self,
        op: &M,
        l1: &Layout,
        rhs: &Self,
        l2: &Layout,
    ) -> Result<()> {
        match (self, rhs) {
            (Self::U8(v1), Self::U8(v2)) => op.f(v1, l1, v2, l2),
            (Self::U32(v1), Self::U32(v2)) => op.f(v1, l1, v2, l2),
            (Self::I16(v1), Self::I16(v2)) => op.f(v1, l1, v2, l2),
            (Self::I32(v1), Self::I32(v2)) => op.f(v1, l1, v2, l2),
            (Self::I64(v1), Self::I64(v2)) => op.f(v1, l1, v2, l2),
            (Self::BF16(v1), Self::BF16(v2)) => op.f(v1, l1, v2, l2),
            (Self::F16(v1), Self::F16(v2)) => op.f(v1, l1, v2, l2),
            (Self::F32(v1), Self::F32(v2)) => op.f(v1, l1, v2, l2),
            (Self::F64(v1), Self::F64(v2)) => op.f(v1, l1, v2, l2),
            (Self::F8E4M3(v1), Self::F8E4M3(v2)) => op.f(v1, l1, v2, l2),
            (v1, v2) => Err(Error::DTypeMismatchBinaryOp {
                lhs: v1.dtype(),
                rhs: v2.dtype(),
                op: M::OP,
            }
            .bt()),
        }
    }

    pub(crate) fn map2_u8<M: Map2U8>(
        &self,
        op: &M,
        l1: &Layout,
        rhs: &Self,
        l2: &Layout,
    ) -> Result<Self> {
        match (self, rhs) {
            (Self::U8(v1), Self::U8(v2)) => Ok(Self::U8(op.f(v1, l1, v2, l2)?)),
            (Self::U32(v1), Self::U32(v2)) => Ok(Self::U8(op.f(v1, l1, v2, l2)?)),
            (Self::I16(v1), Self::I16(v2)) => Ok(Self::U8(op.f(v1, l1, v2, l2)?)),
            (Self::I32(v1), Self::I32(v2)) => Ok(Self::U8(op.f(v1, l1, v2, l2)?)),
            (Self::I64(v1), Self::I64(v2)) => Ok(Self::U8(op.f(v1, l1, v2, l2)?)),
            (Self::BF16(v1), Self::BF16(v2)) => Ok(Self::U8(op.f(v1, l1, v2, l2)?)),
            (Self::F16(v1), Self::F16(v2)) => Ok(Self::U8(op.f(v1, l1, v2, l2)?)),
            (Self::F32(v1), Self::F32(v2)) => Ok(Self::U8(op.f(v1, l1, v2, l2)?)),
            (Self::F64(v1), Self::F64(v2)) => Ok(Self::U8(op.f(v1, l1, v2, l2)?)),
            (Self::F8E4M3(v1), Self::F8E4M3(v2)) => Ok(Self::U8(op.f(v1, l1, v2, l2)?)),
            _ => Err(Error::DTypeMismatchBinaryOp {
                lhs: self.dtype(),
                rhs: rhs.dtype(),
                op: M::OP,
            }
            .bt()),
        }
    }

    fn reduce_index(&self, op: &ReduceIndex, layout: &Layout) -> Result<Self> {
        if op.return_index {
            let indices = match self {
                Self::U8(vs) => op.reduce_indices(vs, layout)?,
                Self::U32(vs) => op.reduce_indices(vs, layout)?,
                Self::I16(vs) => op.reduce_indices(vs, layout)?,
                Self::I32(vs) => op.reduce_indices(vs, layout)?,
                Self::I64(vs) => op.reduce_indices(vs, layout)?,
                Self::BF16(vs) => op.reduce_indices(vs, layout)?,
                Self::F16(vs) => op.reduce_indices(vs, layout)?,
                Self::F32(vs) => op.reduce_indices(vs, layout)?,
                Self::F64(vs) => op.reduce_indices(vs, layout)?,
                Self::F8E4M3(vs) => op.reduce_indices(vs, layout)?,
                Self::F4(_) | Self::I8(_) | Self::F8E8M0(_) => {
                    return Err(Error::UnsupportedDTypeForOp(self.dtype(), "reduce").bt());
                }
            };
            Ok(Self::U32(indices))
        } else {
            match self {
                Self::U8(vs) => Ok(Self::U8(op.reduce_values(vs, layout)?)),
                Self::U32(vs) => Ok(Self::U32(op.reduce_values(vs, layout)?)),
                Self::I16(vs) => Ok(Self::I16(op.reduce_values(vs, layout)?)),
                Self::I32(vs) => Ok(Self::I32(op.reduce_values(vs, layout)?)),
                Self::I64(vs) => Ok(Self::I64(op.reduce_values(vs, layout)?)),
                Self::BF16(vs) => Ok(Self::BF16(op.reduce_values(vs, layout)?)),
                Self::F16(vs) => Ok(Self::F16(op.reduce_values(vs, layout)?)),
                Self::F32(vs) => Ok(Self::F32(op.reduce_values(vs, layout)?)),
                Self::F64(vs) => Ok(Self::F64(op.reduce_values(vs, layout)?)),
                Self::F8E4M3(vs) => Ok(Self::F8E4M3(op.reduce_values(vs, layout)?)),
                Self::F4(_) | Self::I8(_) | Self::F8E8M0(_) => {
                    Err(Error::UnsupportedDTypeForOp(self.dtype(), "reduce").bt())
                }
            }
        }
    }

    /// Sorting indices along the last dimension on the CPU executor.
    pub(crate) fn arg_sort_last_dim(
        &self,
        layout: &Layout,
        asc: bool,
        last_dim: usize,
    ) -> Result<Self> {
        let op = ArgSort { asc, last_dim };
        let indices = CpuExecutor::current()?.run(|| match self {
            Self::U8(vs) => op.asort(vs, layout),
            Self::U32(vs) => op.asort(vs, layout),
            Self::I16(vs) => op.asort(vs, layout),
            Self::I32(vs) => op.asort(vs, layout),
            Self::I64(vs) => op.asort(vs, layout),
            Self::BF16(vs) => op.asort(vs, layout),
            Self::F16(vs) => op.asort(vs, layout),
            Self::F32(vs) => op.asort(vs, layout),
            Self::F64(vs) => op.asort(vs, layout),
            Self::F8E4M3(vs) => op.asort(vs, layout),
            Self::F4(_) | Self::I8(_) | Self::F8E8M0(_) => {
                Err(Error::UnsupportedDTypeForOp(self.dtype(), "argsort").bt())
            }
        })?;
        Ok(Self::U32(indices))
    }
}

macro_rules! integer_binary {
    ($lhs:ident, $rhs:ident, $lhs_l:ident, $rhs_l:ident, $op:ident, $f:expr) => {
        match ($lhs, $rhs) {
            (Self::U8(lhs), Self::U8(rhs)) => {
                Ok(Self::U8(binary_map($lhs_l, $rhs_l, lhs, rhs, $f)))
            }
            (Self::U32(lhs), Self::U32(rhs)) => {
                Ok(Self::U32(binary_map($lhs_l, $rhs_l, lhs, rhs, $f)))
            }
            (Self::I16(lhs), Self::I16(rhs)) => {
                Ok(Self::I16(binary_map($lhs_l, $rhs_l, lhs, rhs, $f)))
            }
            (Self::I32(lhs), Self::I32(rhs)) => {
                Ok(Self::I32(binary_map($lhs_l, $rhs_l, lhs, rhs, $f)))
            }
            (Self::I64(lhs), Self::I64(rhs)) => {
                Ok(Self::I64(binary_map($lhs_l, $rhs_l, lhs, rhs, $f)))
            }
            _ => Err(Error::UnsupportedDTypeForOp($lhs.dtype(), $op.name()).bt()),
        }
    };
}

fn elu<T: num_traits::Float>(v: T, alpha: T) -> T {
    if v.is_sign_positive() {
        v
    } else {
        (v.exp() - T::one()) * alpha
    }
}

impl CpuStorage {
    pub fn as_slice<D: WithDType>(&self) -> Result<&[D]> {
        self.as_slice_ref()
    }

    pub fn concat(storages: &[CpuStorage]) -> Result<CpuStorage> {
        let storage0 = &storages[0];
        let s = match storage0 {
            Self::U8(_) => {
                let storages = storages
                    .iter()
                    .map(|s| match s {
                        Self::U8(s) => Ok(s.as_slice()),
                        _ => crate::bail!("dtype mismatch"),
                    })
                    .collect::<Result<Vec<_>>>()?
                    .concat();
                Self::U8(storages)
            }
            Self::U32(_) => {
                let storages = storages
                    .iter()
                    .map(|s| match s {
                        Self::U32(s) => Ok(s.as_slice()),
                        _ => crate::bail!("dtype mismatch"),
                    })
                    .collect::<Result<Vec<_>>>()?
                    .concat();
                Self::U32(storages)
            }
            Self::I16(_) => {
                let storages = storages
                    .iter()
                    .map(|s| match s {
                        Self::I16(s) => Ok(s.as_slice()),
                        _ => crate::bail!("dtype mismatch"),
                    })
                    .collect::<Result<Vec<_>>>()?
                    .concat();
                Self::I16(storages)
            }
            Self::I32(_) => {
                let storages = storages
                    .iter()
                    .map(|s| match s {
                        Self::I32(s) => Ok(s.as_slice()),
                        _ => crate::bail!("dtype mismatch"),
                    })
                    .collect::<Result<Vec<_>>>()?
                    .concat();
                Self::I32(storages)
            }
            Self::I64(_) => {
                let storages = storages
                    .iter()
                    .map(|s| match s {
                        Self::I64(s) => Ok(s.as_slice()),
                        _ => crate::bail!("dtype mismatch"),
                    })
                    .collect::<Result<Vec<_>>>()?
                    .concat();
                Self::I64(storages)
            }
            Self::BF16(_) => {
                let storages = storages
                    .iter()
                    .map(|s| match s {
                        Self::BF16(s) => Ok(s.as_slice()),
                        _ => crate::bail!("dtype mismatch"),
                    })
                    .collect::<Result<Vec<_>>>()?
                    .concat();
                Self::BF16(storages)
            }
            Self::F16(_) => {
                let storages = storages
                    .iter()
                    .map(|s| match s {
                        Self::F16(s) => Ok(s.as_slice()),
                        _ => crate::bail!("dtype mismatch"),
                    })
                    .collect::<Result<Vec<_>>>()?
                    .concat();
                Self::F16(storages)
            }
            Self::F32(_) => {
                let storages = storages
                    .iter()
                    .map(|s| match s {
                        Self::F32(s) => Ok(s.as_slice()),
                        _ => crate::bail!("dtype mismatch"),
                    })
                    .collect::<Result<Vec<_>>>()?
                    .concat();
                Self::F32(storages)
            }
            Self::F64(_) => {
                let storages = storages
                    .iter()
                    .map(|s| match s {
                        Self::F64(s) => Ok(s.as_slice()),
                        _ => crate::bail!("dtype mismatch"),
                    })
                    .collect::<Result<Vec<_>>>()?
                    .concat();
                Self::F64(storages)
            }
            Self::F8E4M3(_) => {
                let storages = storages
                    .iter()
                    .map(|s| match s {
                        Self::F8E4M3(s) => Ok(s.as_slice()),
                        _ => crate::bail!("dtype mismatch"),
                    })
                    .collect::<Result<Vec<_>>>()?
                    .concat();
                Self::F8E4M3(storages)
            }
            // An F4 storage of an odd count ends in half a byte, so its bytes do not join.
            Self::F4(_) => Err(Error::UnsupportedDTypeForOp(DType::F4, "concat").bt())?,
            // A byte-element storage joins as bytes.
            Self::I8(_) | Self::F8E8M0(_) => {
                let dtype = storages[0].dtype();
                let mut joined = Vec::new();
                for storage in storages {
                    match storage {
                        Self::I8(bytes) | Self::F8E8M0(bytes) if storage.dtype() == dtype => {
                            joined.extend_from_slice(bytes);
                        }
                        _ => crate::bail!("dtype mismatch"),
                    }
                }
                Self::bytes_of(dtype, joined)
            }
        };
        Ok(s)
    }
}

impl CpuStorage {
    pub fn dtype(&self) -> DType {
        match self {
            Self::U8(_) => DType::U8,
            Self::U32(_) => DType::U32,
            Self::I16(_) => DType::I16,
            Self::I32(_) => DType::I32,
            Self::I64(_) => DType::I64,
            Self::BF16(_) => DType::BF16,
            Self::F16(_) => DType::F16,
            Self::F32(_) => DType::F32,
            Self::F64(_) => DType::F64,
            Self::F8E4M3(_) => DType::F8E4M3,
            Self::F4(_) => DType::F4,
            Self::I8(_) => DType::I8,
            Self::F8E8M0(_) => DType::F8E8M0,
        }
    }

    /// The whole elements the storage holds: two packed F4 elements share each byte.
    pub fn elements(&self) -> usize {
        match self {
            Self::U8(values) => values.len(),
            Self::U32(values) => values.len(),
            Self::I16(values) => values.len(),
            Self::I32(values) => values.len(),
            Self::I64(values) => values.len(),
            Self::BF16(values) => values.len(),
            Self::F16(values) => values.len(),
            Self::F32(values) => values.len(),
            Self::F64(values) => values.len(),
            Self::F8E4M3(values) => values.len(),
            Self::F4(values) => values.len() * 2,
            Self::I8(values) | Self::F8E8M0(values) => values.len(),
        }
    }

    pub fn to_dtype(&self, layout: &Layout, dtype: DType) -> Result<Self> {
        // TODO: find a way around the quadratic number of cases below.
        match (self, dtype) {
            (Self::U8(storage), DType::BF16) => {
                let data = unary_map(storage, layout, |v| bf16::from_f32(v as f32));
                Ok(Self::BF16(data))
            }
            (Self::U32(storage), DType::BF16) => {
                let data = unary_map(storage, layout, |v| bf16::from_f32(v as f32));
                Ok(Self::BF16(data))
            }
            (Self::I64(storage), DType::BF16) => {
                let data = unary_map(storage, layout, |v| bf16::from_f32(v as f32));
                Ok(Self::BF16(data))
            }
            (Self::BF16(storage), DType::BF16) => {
                let data = unary_map(storage, layout, |v| v);
                Ok(Self::BF16(data))
            }
            (Self::F16(storage), DType::BF16) => {
                let data = unary_map(storage, layout, |v| bf16::from_f32(v.to_f32()));
                Ok(Self::BF16(data))
            }
            (Self::F32(storage), DType::BF16) => {
                let data = unary_map(storage, layout, bf16::from_f32);
                Ok(Self::BF16(data))
            }
            (Self::F64(storage), DType::BF16) => {
                let data = unary_map(storage, layout, bf16::from_f64);
                Ok(Self::BF16(data))
            }
            (Self::U8(storage), DType::F16) => {
                let data = unary_map(storage, layout, |v| f16::from_f32(v as f32));
                Ok(Self::F16(data))
            }
            (Self::U32(storage), DType::F16) => {
                let data = unary_map(storage, layout, |v| f16::from_f32(v as f32));
                Ok(Self::F16(data))
            }
            (Self::I64(storage), DType::F16) => {
                let data = unary_map(storage, layout, |v| f16::from_f32(v as f32));
                Ok(Self::F16(data))
            }
            (Self::BF16(storage), DType::F16) => {
                let data = unary_map(storage, layout, |v| f16::from_f32(v.to_f32()));
                Ok(Self::F16(data))
            }
            (Self::F16(storage), DType::F16) => {
                let data = unary_map(storage, layout, |v| v);
                Ok(Self::F16(data))
            }
            (Self::F32(storage), DType::F16) => {
                let data = unary_map(storage, layout, f16::from_f32);
                Ok(Self::F16(data))
            }
            (Self::F64(storage), DType::F16) => {
                let data = unary_map(storage, layout, f16::from_f64);
                Ok(Self::F16(data))
            }
            (Self::U8(storage), DType::F32) => {
                let data = unary_map(storage, layout, |v| v as f32);
                Ok(Self::F32(data))
            }
            (Self::U32(storage), DType::F32) => {
                let data = unary_map(storage, layout, |v| v as f32);
                Ok(Self::F32(data))
            }
            (Self::I64(storage), DType::F32) => {
                let data = unary_map(storage, layout, |v| v as f32);
                Ok(Self::F32(data))
            }
            (Self::BF16(storage), DType::F32) => {
                let data = unary_map(storage, layout, |v| v.to_f32());
                Ok(Self::F32(data))
            }
            (Self::F16(storage), DType::F32) => {
                let data = unary_map(storage, layout, |v| v.to_f32());
                Ok(Self::F32(data))
            }
            (Self::F32(storage), DType::F32) => {
                let data = unary_map(storage, layout, |v| v);
                Ok(Self::F32(data))
            }
            (Self::F64(storage), DType::F32) => {
                let data = unary_map(storage, layout, |v| v as f32);
                Ok(Self::F32(data))
            }
            (Self::U8(storage), DType::U8) => {
                let data = unary_map(storage, layout, |v| v);
                Ok(Self::U8(data))
            }
            (Self::BF16(storage), DType::U8) => {
                let data = unary_map(storage, layout, |v| v.to_f32() as u8);
                Ok(Self::U8(data))
            }
            (Self::F16(storage), DType::U8) => {
                let data = unary_map(storage, layout, |v| v.to_f32() as u8);
                Ok(Self::U8(data))
            }
            (Self::F32(storage), DType::U8) => {
                let data = unary_map(storage, layout, |v| v as u8);
                Ok(Self::U8(data))
            }
            (Self::F64(storage), DType::U8) => {
                let data = unary_map(storage, layout, |v| v as u8);
                Ok(Self::U8(data))
            }
            (Self::U32(storage), DType::U8) => {
                let data = unary_map(storage, layout, |v| v as u8);
                Ok(Self::U8(data))
            }
            (Self::I64(storage), DType::U8) => {
                let data = unary_map(storage, layout, |v| v as u8);
                Ok(Self::U8(data))
            }
            (Self::U8(storage), DType::U32) => {
                let data = unary_map(storage, layout, |v| v as u32);
                Ok(Self::U32(data))
            }
            (Self::U32(storage), DType::U32) => {
                let data = unary_map(storage, layout, |v| v);
                Ok(Self::U32(data))
            }
            (Self::I64(storage), DType::U32) => {
                let data = unary_map(storage, layout, |v| v as u32);
                Ok(Self::U32(data))
            }
            (Self::BF16(storage), DType::U32) => {
                let data = unary_map(storage, layout, |v| v.to_f32() as u32);
                Ok(Self::U32(data))
            }
            (Self::F16(storage), DType::U32) => {
                let data = unary_map(storage, layout, |v| v.to_f32() as u32);
                Ok(Self::U32(data))
            }
            (Self::F32(storage), DType::U32) => {
                let data = unary_map(storage, layout, |v| v as u32);
                Ok(Self::U32(data))
            }
            (Self::F64(storage), DType::U32) => {
                let data = unary_map(storage, layout, |v| v as u32);
                Ok(Self::U32(data))
            }
            (Self::U8(storage), DType::I64) => {
                let data = unary_map(storage, layout, |v| v as i64);
                Ok(Self::I64(data))
            }
            (Self::U32(storage), DType::I64) => {
                let data = unary_map(storage, layout, |v| v as i64);
                Ok(Self::I64(data))
            }
            (Self::I64(storage), DType::I64) => {
                let data = unary_map(storage, layout, |v| v);
                Ok(Self::I64(data))
            }
            (Self::BF16(storage), DType::I64) => {
                let data = unary_map(storage, layout, |v| v.to_f32() as i64);
                Ok(Self::I64(data))
            }
            (Self::F16(storage), DType::I64) => {
                let data = unary_map(storage, layout, |v| v.to_f32() as i64);
                Ok(Self::I64(data))
            }
            (Self::F32(storage), DType::I64) => {
                let data = unary_map(storage, layout, |v| v as i64);
                Ok(Self::I64(data))
            }
            (Self::F64(storage), DType::I64) => {
                let data = unary_map(storage, layout, |v| v as i64);
                Ok(Self::I64(data))
            }
            (Self::U8(storage), DType::F64) => {
                let data = unary_map(storage, layout, |v| v as f64);
                Ok(Self::F64(data))
            }
            (Self::U32(storage), DType::F64) => {
                let data = unary_map(storage, layout, |v| v as f64);
                Ok(Self::F64(data))
            }
            (Self::I64(storage), DType::F64) => {
                let data = unary_map(storage, layout, |v| v as f64);
                Ok(Self::F64(data))
            }
            (Self::BF16(storage), DType::F64) => {
                let data = unary_map(storage, layout, |v| v.to_f64());
                Ok(Self::F64(data))
            }
            (Self::F16(storage), DType::F64) => {
                let data = unary_map(storage, layout, |v| v.to_f64());
                Ok(Self::F64(data))
            }
            (Self::F32(storage), DType::F64) => {
                let data = unary_map(storage, layout, |v| v as f64);
                Ok(Self::F64(data))
            }
            (Self::F64(storage), DType::F64) => {
                let data = unary_map(storage, layout, |v| v);
                Ok(Self::F64(data))
            }
            // Conversions to F8E4M3
            (Self::U8(storage), DType::F8E4M3) => {
                let data = unary_map(storage, layout, |v| F8E4M3::from_f32(v as f32));
                Ok(Self::F8E4M3(data))
            }
            (Self::U32(storage), DType::F8E4M3) => {
                let data = unary_map(storage, layout, |v| F8E4M3::from_f32(v as f32));
                Ok(Self::F8E4M3(data))
            }
            (Self::I64(storage), DType::F8E4M3) => {
                let data = unary_map(storage, layout, |v| F8E4M3::from_f32(v as f32));
                Ok(Self::F8E4M3(data))
            }
            (Self::BF16(storage), DType::F8E4M3) => {
                let data = unary_map(storage, layout, |v| F8E4M3::from_f32(v.to_f32()));
                Ok(Self::F8E4M3(data))
            }
            (Self::F16(storage), DType::F8E4M3) => {
                let data = unary_map(storage, layout, |v| F8E4M3::from_f32(v.to_f32()));
                Ok(Self::F8E4M3(data))
            }
            (Self::F32(storage), DType::F8E4M3) => {
                let data = unary_map(storage, layout, F8E4M3::from_f32);
                Ok(Self::F8E4M3(data))
            }
            (Self::F64(storage), DType::F8E4M3) => {
                let data = unary_map(storage, layout, F8E4M3::from_f64);
                Ok(Self::F8E4M3(data))
            }
            (Self::F8E4M3(storage), DType::F8E4M3) => {
                let data = unary_map(storage, layout, |v| v);
                Ok(Self::F8E4M3(data))
            }
            // Conversions from F8E4M3
            (Self::F8E4M3(storage), DType::U8) => {
                let data = unary_map(storage, layout, |v| v.to_f32() as u8);
                Ok(Self::U8(data))
            }
            (Self::F8E4M3(storage), DType::U32) => {
                let data = unary_map(storage, layout, |v| v.to_f32() as u32);
                Ok(Self::U32(data))
            }
            (Self::F8E4M3(storage), DType::I64) => {
                let data = unary_map(storage, layout, |v| v.to_f32() as i64);
                Ok(Self::I64(data))
            }
            (Self::F8E4M3(storage), DType::BF16) => {
                let data = unary_map(storage, layout, |v| bf16::from_f32(v.to_f32()));
                Ok(Self::BF16(data))
            }
            (Self::F8E4M3(storage), DType::F16) => {
                let data = unary_map(storage, layout, |v| f16::from_f32(v.to_f32()));
                Ok(Self::F16(data))
            }
            (Self::F8E4M3(storage), DType::F32) => {
                let data = unary_map(storage, layout, |v| v.to_f32());
                Ok(Self::F32(data))
            }
            (Self::F8E4M3(storage), DType::F64) => {
                let data = unary_map(storage, layout, |v| v.to_f64());
                Ok(Self::F64(data))
            }
            // Conversions to I16
            (Self::U8(storage), DType::I16) => {
                let data = unary_map(storage, layout, |v| v as i16);
                Ok(Self::I16(data))
            }
            (Self::U32(storage), DType::I16) => {
                let data = unary_map(storage, layout, |v| v as i16);
                Ok(Self::I16(data))
            }
            (Self::I16(storage), DType::I16) => {
                let data = unary_map(storage, layout, |v| v);
                Ok(Self::I16(data))
            }
            (Self::I32(storage), DType::I16) => {
                let data = unary_map(storage, layout, |v| v as i16);
                Ok(Self::I16(data))
            }
            (Self::I64(storage), DType::I16) => {
                let data = unary_map(storage, layout, |v| v as i16);
                Ok(Self::I16(data))
            }
            (Self::BF16(storage), DType::I16) => {
                let data = unary_map(storage, layout, |v| v.to_f32() as i16);
                Ok(Self::I16(data))
            }
            (Self::F16(storage), DType::I16) => {
                let data = unary_map(storage, layout, |v| v.to_f32() as i16);
                Ok(Self::I16(data))
            }
            (Self::F32(storage), DType::I16) => {
                let data = unary_map(storage, layout, |v| v as i16);
                Ok(Self::I16(data))
            }
            (Self::F64(storage), DType::I16) => {
                let data = unary_map(storage, layout, |v| v as i16);
                Ok(Self::I16(data))
            }
            (Self::F8E4M3(storage), DType::I16) => {
                let data = unary_map(storage, layout, |v| v.to_f32() as i16);
                Ok(Self::I16(data))
            }
            // Conversions to I32
            (Self::U8(storage), DType::I32) => {
                let data = unary_map(storage, layout, |v| v as i32);
                Ok(Self::I32(data))
            }
            (Self::U32(storage), DType::I32) => {
                let data = unary_map(storage, layout, |v| v as i32);
                Ok(Self::I32(data))
            }
            (Self::I16(storage), DType::I32) => {
                let data = unary_map(storage, layout, |v| v as i32);
                Ok(Self::I32(data))
            }
            (Self::I32(storage), DType::I32) => {
                let data = unary_map(storage, layout, |v| v);
                Ok(Self::I32(data))
            }
            (Self::I64(storage), DType::I32) => {
                let data = unary_map(storage, layout, |v| v as i32);
                Ok(Self::I32(data))
            }
            (Self::BF16(storage), DType::I32) => {
                let data = unary_map(storage, layout, |v| v.to_f32() as i32);
                Ok(Self::I32(data))
            }
            (Self::F16(storage), DType::I32) => {
                let data = unary_map(storage, layout, |v| v.to_f32() as i32);
                Ok(Self::I32(data))
            }
            (Self::F32(storage), DType::I32) => {
                let data = unary_map(storage, layout, |v| v as i32);
                Ok(Self::I32(data))
            }
            (Self::F64(storage), DType::I32) => {
                let data = unary_map(storage, layout, |v| v as i32);
                Ok(Self::I32(data))
            }
            (Self::F8E4M3(storage), DType::I32) => {
                let data = unary_map(storage, layout, |v| v.to_f32() as i32);
                Ok(Self::I32(data))
            }
            // Conversions from I16
            (Self::I16(storage), DType::U8) => {
                let data = unary_map(storage, layout, |v| v as u8);
                Ok(Self::U8(data))
            }
            (Self::I16(storage), DType::U32) => {
                let data = unary_map(storage, layout, |v| v as u32);
                Ok(Self::U32(data))
            }
            (Self::I16(storage), DType::I64) => {
                let data = unary_map(storage, layout, |v| v as i64);
                Ok(Self::I64(data))
            }
            (Self::I16(storage), DType::BF16) => {
                let data = unary_map(storage, layout, |v| bf16::from_f32(v as f32));
                Ok(Self::BF16(data))
            }
            (Self::I16(storage), DType::F16) => {
                let data = unary_map(storage, layout, |v| f16::from_f32(v as f32));
                Ok(Self::F16(data))
            }
            (Self::I16(storage), DType::F32) => {
                let data = unary_map(storage, layout, |v| v as f32);
                Ok(Self::F32(data))
            }
            (Self::I16(storage), DType::F64) => {
                let data = unary_map(storage, layout, |v| v as f64);
                Ok(Self::F64(data))
            }
            (Self::I16(storage), DType::F8E4M3) => {
                let data = unary_map(storage, layout, |v| F8E4M3::from_f32(v as f32));
                Ok(Self::F8E4M3(data))
            }
            // Conversions from I32
            (Self::I32(storage), DType::U8) => {
                let data = unary_map(storage, layout, |v| v as u8);
                Ok(Self::U8(data))
            }
            (Self::I32(storage), DType::U32) => {
                let data = unary_map(storage, layout, |v| v as u32);
                Ok(Self::U32(data))
            }
            (Self::I32(storage), DType::I64) => {
                let data = unary_map(storage, layout, |v| v as i64);
                Ok(Self::I64(data))
            }
            (Self::I32(storage), DType::BF16) => {
                let data = unary_map(storage, layout, |v| bf16::from_f32(v as f32));
                Ok(Self::BF16(data))
            }
            (Self::I32(storage), DType::F16) => {
                let data = unary_map(storage, layout, |v| f16::from_f32(v as f32));
                Ok(Self::F16(data))
            }
            (Self::I32(storage), DType::F32) => {
                let data = unary_map(storage, layout, |v| v as f32);
                Ok(Self::F32(data))
            }
            (Self::I32(storage), DType::F64) => {
                let data = unary_map(storage, layout, |v| v as f64);
                Ok(Self::F64(data))
            }
            (Self::I32(storage), DType::F8E4M3) => {
                let data = unary_map(storage, layout, |v| F8E4M3::from_f32(v as f32));
                Ok(Self::F8E4M3(data))
            }
            // F4 elements are stored packed: no conversion reads or writes them.
            (_, DType::F4) => Err(Error::UnsupportedDTypeForOp(dtype, "to_dtype").bt()),
            // A byte-element type converts to nothing but itself, which copies its bytes.
            (Self::I8(bytes) | Self::F8E8M0(bytes), target) if target == self.dtype() => {
                Ok(Self::bytes_of(target, unary_map(bytes, layout, |v| v)))
            }
            (Self::I8(_) | Self::F8E8M0(_), _) | (_, DType::I8 | DType::F8E8M0) => {
                Err(Error::UnsupportedDTypeForOp(dtype, "to_dtype").bt())
            }
            (Self::F4(_), _) => Err(Error::UnsupportedDTypeForOp(DType::F4, "to_dtype").bt()),
        }
    }

    pub fn reduce(&self, op: ReduceOp, layout: &Layout, reduce_dims: &[usize]) -> Result<Self> {
        match op {
            ReduceOp::Sum => {
                let src_dims = layout.dims();
                let mut dst_dims = src_dims.to_vec();
                for &dim in reduce_dims.iter() {
                    dst_dims[dim] = 1;
                }
                let dst_shape = Shape::from(dst_dims);
                let mut reduce_dims = reduce_dims.to_vec();
                // Sort the reduce_dims as they have to be processed from left to right when converting the
                // indexes.
                reduce_dims.sort();
                let reduce_dims_and_stride: Vec<_> = reduce_dims
                    .iter()
                    .map(|&d| (src_dims[d], src_dims[d + 1..].iter().product::<usize>()))
                    .collect();
                self.map1(
                    &ReduceSum {
                        dst_shape: &dst_shape,
                        reduce_dims: &reduce_dims,
                        reduce_dims_and_stride,
                    },
                    layout,
                )
            }
            ReduceOp::Min | ReduceOp::ArgMin | ReduceOp::Max | ReduceOp::ArgMax => {
                let reduce_dim_index = match reduce_dims {
                    [reduce_dim_index] => *reduce_dim_index,
                    _ => {
                        let op = match op {
                            ReduceOp::Min => "min",
                            ReduceOp::ArgMin => "argmin",
                            ReduceOp::Max => "max",
                            ReduceOp::ArgMax => "argmax",
                            _ => unreachable!(),
                        };
                        let dims = reduce_dims.to_vec();
                        Err(Error::OnlySingleDimension { op, dims })?
                    }
                };
                let (use_min, return_index) = match op {
                    ReduceOp::Min => (true, false),
                    ReduceOp::ArgMin => (true, true),
                    ReduceOp::Max => (false, false),
                    ReduceOp::ArgMax => (false, true),
                    _ => unreachable!(),
                };
                self.reduce_index(
                    &ReduceIndex {
                        reduce_dim_index,
                        use_min,
                        return_index,
                    },
                    layout,
                )
            }
        }
    }

    pub fn cmp(&self, op: CmpOp, rhs: &Self, lhs_l: &Layout, rhs_l: &Layout) -> Result<Self> {
        self.map2_u8(&Cmp(op), lhs_l, rhs, rhs_l)
    }

    pub fn affine(&self, layout: &Layout, mul: f64, add: f64) -> Result<Self> {
        self.map1(&Affine(mul, add), layout)
    }

    pub fn avg_pool2d(
        &self,
        layout: &Layout,
        kernel_size: (usize, usize),
        stride: (usize, usize),
    ) -> Result<Self> {
        self.map1(&AvgPool2D(kernel_size, stride), layout)
    }

    pub fn max_pool2d(
        &self,
        layout: &Layout,
        kernel_size: (usize, usize),
        stride: (usize, usize),
    ) -> Result<Self> {
        self.map1(&MaxPool2D(kernel_size, stride), layout)
    }

    pub fn upsample_nearest1d(&self, layout: &Layout, sz: usize) -> Result<Self> {
        self.map1(&UpsampleNearest1D(sz), layout)
    }

    pub fn upsample_nearest2d(&self, layout: &Layout, h: usize, w: usize) -> Result<Self> {
        self.map1(&UpsampleNearest2D(h, w), layout)
    }

    pub fn upsample_bilinear2d(
        &self,
        layout: &Layout,
        h: usize,
        w: usize,
        align_corners: bool,
        scale_h: Option<f64>,
        scale_w: Option<f64>,
    ) -> Result<Self> {
        self.map1(
            &UpsampleBilinear2D {
                target_h: h,
                target_w: w,
                align_corners,
                scale_h_factor: scale_h,
                scale_w_factor: scale_w,
            },
            layout,
        )
    }

    pub fn powf(&self, layout: &Layout, e: f64) -> Result<Self> {
        use num_traits::Float;
        // TODO: Have some generic map for functions that apply on num_traits::Float elements.
        match self {
            Self::BF16(storage) => {
                let data = unary_map(storage, layout, |v| v.powf(bf16::from_f64(e)));
                Ok(Self::BF16(data))
            }
            Self::F16(storage) => {
                let data = unary_map(storage, layout, |v| v.powf(f16::from_f64(e)));
                Ok(Self::F16(data))
            }
            Self::F32(storage) => {
                let data = unary_map(storage, layout, |v| v.powf(e as f32));
                Ok(Self::F32(data))
            }
            Self::F64(storage) => {
                let data = unary_map(storage, layout, |v| v.powf(e));
                Ok(Self::F64(data))
            }
            Self::F8E4M3(storage) => {
                let data = unary_map(storage, layout, |v| v.powf(F8E4M3::from_f64(e)));
                Ok(Self::F8E4M3(data))
            }
            Self::U8(_) => Err(Error::UnsupportedDTypeForOp(DType::U8, "powf").bt()),
            Self::U32(_) => Err(Error::UnsupportedDTypeForOp(DType::U32, "powf").bt()),
            Self::I16(_) => Err(Error::UnsupportedDTypeForOp(DType::I16, "powf").bt()),
            Self::I32(_) => Err(Error::UnsupportedDTypeForOp(DType::I32, "powf").bt()),
            Self::I64(_) => Err(Error::UnsupportedDTypeForOp(DType::I64, "powf").bt()),
            Self::F4(_) | Self::I8(_) | Self::F8E8M0(_) => {
                Err(Error::UnsupportedDTypeForOp(self.dtype(), "powf").bt())
            }
        }
    }

    pub fn elu(&self, layout: &Layout, alpha: f64) -> Result<Self> {
        // TODO: Have some generic map for functions that apply on num_traits::Float elements.
        match self {
            Self::BF16(storage) => {
                let data = unary_map(storage, layout, |v| elu(v, bf16::from_f64(alpha)));
                Ok(Self::BF16(data))
            }
            Self::F16(storage) => {
                let data = unary_map(storage, layout, |v| elu(v, f16::from_f64(alpha)));
                Ok(Self::F16(data))
            }
            Self::F32(storage) => {
                let data = unary_map(storage, layout, |v| elu(v, f32::from_f64(alpha)));
                Ok(Self::F32(data))
            }
            Self::F64(storage) => {
                let data = unary_map(storage, layout, |v| elu(v, alpha));
                Ok(Self::F64(data))
            }
            Self::F8E4M3(storage) => {
                let data = unary_map(storage, layout, |v| elu(v, F8E4M3::from_f64(alpha)));
                Ok(Self::F8E4M3(data))
            }
            Self::U8(_) => Err(Error::UnsupportedDTypeForOp(DType::U8, "elu").bt()),
            Self::U32(_) => Err(Error::UnsupportedDTypeForOp(DType::U32, "elu").bt()),
            Self::I16(_) => Err(Error::UnsupportedDTypeForOp(DType::I16, "elu").bt()),
            Self::I32(_) => Err(Error::UnsupportedDTypeForOp(DType::I32, "elu").bt()),
            Self::I64(_) => Err(Error::UnsupportedDTypeForOp(DType::I64, "elu").bt()),
            Self::F4(_) | Self::I8(_) | Self::F8E8M0(_) => {
                Err(Error::UnsupportedDTypeForOp(self.dtype(), "elu").bt())
            }
        }
    }

    /// `op` of every element. An operation whose result on an integer is no integer of its
    /// type (`exp`, `neg` of an unsigned value, ...) is an error on an integer storage.
    pub fn unary(&self, op: UnaryOp, layout: &Layout) -> Result<Self> {
        match op {
            UnaryOp::Exp => self.float_unary_impl::<op::Exp>(layout),
            UnaryOp::Log => self.float_unary_impl::<op::Log>(layout),
            UnaryOp::Sin => self.float_unary_impl::<op::Sin>(layout),
            UnaryOp::Cos => self.float_unary_impl::<op::Cos>(layout),
            UnaryOp::Abs => self.unary_impl::<op::Abs>(layout),
            UnaryOp::Neg => self.float_unary_impl::<op::Neg>(layout),
            UnaryOp::Recip => self.float_unary_impl::<op::Recip>(layout),
            UnaryOp::Sqr => self.float_unary_impl::<op::Sqr>(layout),
            UnaryOp::Sqrt => self.float_unary_impl::<op::Sqrt>(layout),
            UnaryOp::Gelu => self.float_unary_impl::<op::Gelu>(layout),
            UnaryOp::GeluErf => self.float_unary_impl::<op::GeluErf>(layout),
            UnaryOp::Erf => self.float_unary_impl::<op::Erf>(layout),
            UnaryOp::Relu => self.unary_impl::<op::Relu>(layout),
            UnaryOp::Silu => self.float_unary_impl::<op::Silu>(layout),
            UnaryOp::Sigmoid => self.float_unary_impl::<op::Sigmoid>(layout),
            UnaryOp::Tanh => self.float_unary_impl::<op::Tanh>(layout),
            UnaryOp::Floor => self.unary_impl::<op::Floor>(layout),
            UnaryOp::Ceil => self.unary_impl::<op::Ceil>(layout),
            UnaryOp::Round => self.unary_impl::<op::Round>(layout),
            UnaryOp::Sign => self.unary_impl::<op::Sign>(layout),
        }
    }

    pub fn binary(&self, op: BinaryOp, rhs: &Self, lhs_l: &Layout, rhs_l: &Layout) -> Result<Self> {
        // An integer quotient and its remainder have no value for a zero divisor.
        if matches!(op, BinaryOp::Div | BinaryOp::Remainder) && rhs.views_integer_zero(rhs_l) {
            crate::bail!(
                "integer division by zero in {}: the right operand holds a zero",
                op.name()
            )
        }

        match op {
            BinaryOp::Add => self.binary_impl::<op::Add>(rhs, lhs_l, rhs_l),
            BinaryOp::Mul => self.binary_impl::<op::Mul>(rhs, lhs_l, rhs_l),
            BinaryOp::Sub => self.binary_impl::<op::Sub>(rhs, lhs_l, rhs_l),
            BinaryOp::Div => self.binary_impl::<op::Div>(rhs, lhs_l, rhs_l),
            BinaryOp::Maximum => self.binary_impl::<op::Maximum>(rhs, lhs_l, rhs_l),
            BinaryOp::Minimum => self.binary_impl::<op::Minimum>(rhs, lhs_l, rhs_l),
            BinaryOp::Remainder => {
                integer_binary!(self, rhs, lhs_l, rhs_l, op, op::remainder)
            }
            BinaryOp::BitwiseAnd => {
                integer_binary!(self, rhs, lhs_l, rhs_l, op, |x, y| x & y)
            }
            BinaryOp::BitwiseOr => {
                integer_binary!(self, rhs, lhs_l, rhs_l, op, |x, y| x | y)
            }
            BinaryOp::BitwiseXor => {
                integer_binary!(self, rhs, lhs_l, rhs_l, op, |x, y| x ^ y)
            }
            BinaryOp::BitwiseLeftShift => {
                integer_binary!(self, rhs, lhs_l, rhs_l, op, |x, y| x
                    .wrapping_shl(op::shift_count(y)))
            }
            BinaryOp::BitwiseRightShift => {
                integer_binary!(self, rhs, lhs_l, rhs_l, op, |x, y| x
                    .wrapping_shr(op::shift_count(y)))
            }
        }
    }

    /// Whether the storage holds integers and `layout` views a zero among them.
    fn views_integer_zero(&self, layout: &Layout) -> bool {
        fn views_zero<T: WithDType>(values: &[T], layout: &Layout) -> bool {
            match layout.contiguous_offsets() {
                Some((start, end)) => values[start..end].iter().any(T::is_zero),
                None => layout.strided_index().any(|index| values[index].is_zero()),
            }
        }

        match self {
            Self::U8(values) => views_zero(values, layout),
            Self::U32(values) => views_zero(values, layout),
            Self::I16(values) => views_zero(values, layout),
            Self::I32(values) => views_zero(values, layout),
            Self::I64(values) => views_zero(values, layout),
            _ => false,
        }
    }

    /// The bytes of the storage read as elements of `dtype`, an element type of whole bytes: a
    /// storage that holds the same bytes at the same positions, the bytes past its last whole
    /// element left out.
    ///
    /// The storage is a vector of one element type, so the result is a vector of its own and
    /// does not share memory with `self`.
    pub fn view(&self, dtype: DType) -> Result<Self> {
        /// The bytes of the elements `values` holds.
        fn bytes_of<T: WithDType>(values: &[T]) -> &[u8] {
            // SAFETY: every element type of a tensor is plain data without padding, so its
            // elements are `size_of_val(values)` initialized bytes.
            unsafe {
                std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values))
            }
        }

        /// The elements whose bytes are `bytes`.
        ///
        /// # Safety
        ///
        /// Every bit pattern is a value of `T`.
        unsafe fn elements_of<T: Copy>(bytes: &[u8]) -> Vec<T> {
            let count = bytes.len() / std::mem::size_of::<T>();
            let mut elements = Vec::<T>::with_capacity(count);

            // SAFETY: the vector's buffer holds `count` elements, which are the bytes copied
            // into it, and the two buffers are distinct allocations.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    elements.as_mut_ptr().cast(),
                    count * std::mem::size_of::<T>(),
                );
                elements.set_len(count);
            }
            elements
        }

        let from = self.dtype();
        if from.size_in_bytes().is_none() || dtype.size_in_bytes().is_none() {
            crate::bail!(
                "cannot view {from:?} elements as {dtype:?}: one of them is narrower than a byte"
            )
        }

        let bytes = match self {
            Self::U8(values) => values.as_slice(),
            Self::U32(values) => bytes_of(values),
            Self::I16(values) => bytes_of(values),
            Self::I32(values) => bytes_of(values),
            Self::I64(values) => bytes_of(values),
            Self::BF16(values) => bytes_of(values),
            Self::F16(values) => bytes_of(values),
            Self::F32(values) => bytes_of(values),
            Self::F64(values) => bytes_of(values),
            Self::F8E4M3(values) => bytes_of(values),
            Self::I8(values) | Self::F8E8M0(values) => values.as_slice(),
            // Narrower than a byte: refused above.
            Self::F4(values) => values.as_slice(),
        };

        // SAFETY: every bit pattern is a value of each integer and float element type.
        let storage = unsafe {
            match dtype {
                DType::U8 => Self::U8(elements_of(bytes)),
                DType::U32 => Self::U32(elements_of(bytes)),
                DType::I16 => Self::I16(elements_of(bytes)),
                DType::I32 => Self::I32(elements_of(bytes)),
                DType::I64 => Self::I64(elements_of(bytes)),
                DType::BF16 => Self::BF16(elements_of(bytes)),
                DType::F16 => Self::F16(elements_of(bytes)),
                DType::F32 => Self::F32(elements_of(bytes)),
                DType::F64 => Self::F64(elements_of(bytes)),
                DType::F8E4M3 => Self::F8E4M3(elements_of(bytes)),
                DType::I8 | DType::F8E8M0 => Self::bytes_of(dtype, bytes.to_vec()),
                DType::F4 => return Err(Error::UnsupportedDTypeForOp(dtype, "view").bt()),
            }
        };
        Ok(storage)
    }

    /// `B` of every element of a storage of any element type but F4.
    pub fn unary_impl<B: IntUnaryOpT>(&self, layout: &Layout) -> Result<Self> {
        match self {
            Self::U8(storage) => Ok(Self::U8(unary_map(storage, layout, B::u8))),
            Self::U32(storage) => Ok(Self::U32(unary_map(storage, layout, B::u32))),
            Self::I16(storage) => Ok(Self::I16(unary_map(storage, layout, B::i16))),
            Self::I32(storage) => Ok(Self::I32(unary_map(storage, layout, B::i32))),
            Self::I64(storage) => Ok(Self::I64(unary_map(storage, layout, B::i64))),
            _ => self.float_unary_impl::<B>(layout),
        }
    }

    /// `B` of every element of a floating storage; an error for any other.
    pub fn float_unary_impl<B: UnaryOpT>(&self, layout: &Layout) -> Result<Self> {
        match self {
            Self::BF16(storage) => {
                let data = unary_map_vec_par(
                    CpuExecutor::current()?,
                    storage,
                    layout,
                    B::bf16,
                    B::bf16_vec,
                );
                Ok(Self::BF16(data))
            }
            Self::F16(storage) => {
                let data =
                    unary_map_vec_par(CpuExecutor::current()?, storage, layout, B::f16, B::f16_vec);
                Ok(Self::F16(data))
            }
            Self::F32(storage) => {
                let data =
                    unary_map_vec_par(CpuExecutor::current()?, storage, layout, B::f32, B::f32_vec);
                Ok(Self::F32(data))
            }
            Self::F64(storage) => {
                let data =
                    unary_map_vec_par(CpuExecutor::current()?, storage, layout, B::f64, B::f64_vec);
                Ok(Self::F64(data))
            }
            Self::F8E4M3(storage) => Ok(Self::F8E4M3(unary_map(storage, layout, B::f8e4m3))),
            Self::U8(_)
            | Self::U32(_)
            | Self::I16(_)
            | Self::I32(_)
            | Self::I64(_)
            | Self::F4(_)
            | Self::I8(_)
            | Self::F8E8M0(_) => Err(Error::UnsupportedDTypeForOp(self.dtype(), B::NAME).bt()),
        }
    }

    pub fn binary_impl<B: BinaryOpT>(
        &self,
        rhs: &Self,
        lhs_l: &Layout,
        rhs_l: &Layout,
    ) -> Result<Self> {
        match (self, rhs) {
            (Self::BF16(lhs), Self::BF16(rhs)) => {
                let data = binary_map_vec_par(
                    CpuExecutor::current()?,
                    lhs_l,
                    rhs_l,
                    lhs,
                    rhs,
                    B::bf16,
                    B::bf16_vec,
                    B::bf16_scalar_vec,
                );
                Ok(Self::BF16(data))
            }
            (Self::F16(lhs), Self::F16(rhs)) => {
                let data = binary_map_vec_par(
                    CpuExecutor::current()?,
                    lhs_l,
                    rhs_l,
                    lhs,
                    rhs,
                    B::f16,
                    B::f16_vec,
                    B::f16_scalar_vec,
                );
                Ok(Self::F16(data))
            }
            (Self::F32(lhs), Self::F32(rhs)) => {
                let data = binary_map_vec_par(
                    CpuExecutor::current()?,
                    lhs_l,
                    rhs_l,
                    lhs,
                    rhs,
                    B::f32,
                    B::f32_vec,
                    B::f32_scalar_vec,
                );
                Ok(Self::F32(data))
            }
            (Self::F64(lhs), Self::F64(rhs)) => {
                let data = binary_map_vec_par(
                    CpuExecutor::current()?,
                    lhs_l,
                    rhs_l,
                    lhs,
                    rhs,
                    B::f64,
                    B::f64_vec,
                    B::f64_scalar_vec,
                );
                Ok(Self::F64(data))
            }
            (Self::U32(lhs), Self::U32(rhs)) => {
                let data = binary_map_vec_par(
                    CpuExecutor::current()?,
                    lhs_l,
                    rhs_l,
                    lhs,
                    rhs,
                    B::u32,
                    B::u32_vec,
                    B::u32_scalar_vec,
                );
                Ok(Self::U32(data))
            }
            (Self::I16(lhs), Self::I16(rhs)) => {
                let data = binary_map_vec_par(
                    CpuExecutor::current()?,
                    lhs_l,
                    rhs_l,
                    lhs,
                    rhs,
                    B::i16,
                    B::i16_vec,
                    B::i16_scalar_vec,
                );
                Ok(Self::I16(data))
            }
            (Self::I32(lhs), Self::I32(rhs)) => {
                let data = binary_map_vec_par(
                    CpuExecutor::current()?,
                    lhs_l,
                    rhs_l,
                    lhs,
                    rhs,
                    B::i32,
                    B::i32_vec,
                    B::i32_scalar_vec,
                );
                Ok(Self::I32(data))
            }
            (Self::I64(lhs), Self::I64(rhs)) => {
                let data = binary_map_vec_par(
                    CpuExecutor::current()?,
                    lhs_l,
                    rhs_l,
                    lhs,
                    rhs,
                    B::i64,
                    B::i64_vec,
                    B::i64_scalar_vec,
                );
                Ok(Self::I64(data))
            }
            (Self::U8(lhs), Self::U8(rhs)) => {
                let data =
                    binary_map_vec(lhs_l, rhs_l, lhs, rhs, B::u8, B::u8_vec, B::u8_scalar_vec);
                Ok(Self::U8(data))
            }
            (Self::F8E4M3(lhs), Self::F8E4M3(rhs)) => {
                let data = binary_map(lhs_l, rhs_l, lhs, rhs, B::f8e4m3);
                Ok(Self::F8E4M3(data))
            }
            _ => {
                // This should be covered by the dtype check above.
                Err(Error::DTypeMismatchBinaryOp {
                    lhs: self.dtype(),
                    rhs: rhs.dtype(),
                    op: B::NAME,
                }
                .bt())
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn copy2d(
        &self,
        dst: &mut Self,
        d1: usize,
        d2: usize,
        src_s: usize,
        dst_s: usize,
        src_o: usize,
        dst_o: usize,
    ) -> Result<()> {
        match (self, dst) {
            (Self::U8(src), Self::U8(dst)) => copy2d_(src, dst, d1, d2, src_s, dst_s, src_o, dst_o),
            (Self::U32(src), Self::U32(dst)) => {
                copy2d_(src, dst, d1, d2, src_s, dst_s, src_o, dst_o)
            }
            (Self::I16(src), Self::I16(dst)) => {
                copy2d_(src, dst, d1, d2, src_s, dst_s, src_o, dst_o)
            }
            (Self::I32(src), Self::I32(dst)) => {
                copy2d_(src, dst, d1, d2, src_s, dst_s, src_o, dst_o)
            }
            (Self::I64(src), Self::I64(dst)) => {
                copy2d_(src, dst, d1, d2, src_s, dst_s, src_o, dst_o)
            }
            (Self::BF16(src), Self::BF16(dst)) => {
                copy2d_(src, dst, d1, d2, src_s, dst_s, src_o, dst_o)
            }
            (Self::F16(src), Self::F16(dst)) => {
                copy2d_(src, dst, d1, d2, src_s, dst_s, src_o, dst_o)
            }
            (Self::F32(src), Self::F32(dst)) => {
                copy2d_(src, dst, d1, d2, src_s, dst_s, src_o, dst_o)
            }
            (Self::F64(src), Self::F64(dst)) => {
                copy2d_(src, dst, d1, d2, src_s, dst_s, src_o, dst_o)
            }
            (Self::F8E4M3(src), Self::F8E4M3(dst)) => {
                copy2d_(src, dst, d1, d2, src_s, dst_s, src_o, dst_o)
            }
            // Byte elements copy as bytes.
            (Self::I8(src), Self::I8(dst)) | (Self::F8E8M0(src), Self::F8E8M0(dst)) => {
                copy2d_(src, dst, d1, d2, src_s, dst_s, src_o, dst_o)
            }
            // Two F4 elements share a byte: no element offset addresses one.
            (Self::F4(_), Self::F4(_)) => {
                return Err(Error::UnsupportedDTypeForOp(DType::F4, "copy2d").bt());
            }
            (_, dst) => {
                return Err(Error::DTypeMismatchBinaryOp {
                    lhs: self.dtype(),
                    rhs: dst.dtype(),
                    op: "copy2d",
                }
                .bt());
            }
        }
        Ok(())
    }

    pub fn copy_strided_src(
        &self,
        dst: &mut Self,
        dst_offset: usize,
        src_l: &Layout,
    ) -> Result<()> {
        match (self, dst) {
            (Self::U8(src), Self::U8(dst)) => copy_strided_src_(src, dst, dst_offset, src_l),
            (Self::U32(src), Self::U32(dst)) => copy_strided_src_(src, dst, dst_offset, src_l),
            (Self::I16(src), Self::I16(dst)) => copy_strided_src_(src, dst, dst_offset, src_l),
            (Self::I32(src), Self::I32(dst)) => copy_strided_src_(src, dst, dst_offset, src_l),
            (Self::I64(src), Self::I64(dst)) => copy_strided_src_(src, dst, dst_offset, src_l),
            (Self::BF16(src), Self::BF16(dst)) => copy_strided_src_(src, dst, dst_offset, src_l),
            (Self::F16(src), Self::F16(dst)) => copy_strided_src_(src, dst, dst_offset, src_l),
            (Self::F32(src), Self::F32(dst)) => copy_strided_src_(src, dst, dst_offset, src_l),
            (Self::F64(src), Self::F64(dst)) => copy_strided_src_(src, dst, dst_offset, src_l),
            (Self::F8E4M3(src), Self::F8E4M3(dst)) => {
                copy_strided_src_(src, dst, dst_offset, src_l)
            }
            // Byte elements copy as bytes.
            (Self::I8(src), Self::I8(dst)) | (Self::F8E8M0(src), Self::F8E8M0(dst)) => {
                copy_strided_src_(src, dst, dst_offset, src_l)
            }
            // Two F4 elements share a byte: no stride addresses one.
            (Self::F4(_), Self::F4(_)) => {
                return Err(Error::UnsupportedDTypeForOp(DType::F4, "copy_strided").bt());
            }
            (_, dst) => {
                // This should be covered by the dtype check above.
                return Err(Error::DTypeMismatchBinaryOp {
                    lhs: self.dtype(),
                    rhs: dst.dtype(),
                    op: "copy_strided",
                }
                .bt());
            }
        }
        Ok(())
    }

    pub fn where_cond(
        &self,
        layout: &Layout,
        t: &Self,
        t_l: &Layout,
        f: &Self,
        f_l: &Layout,
    ) -> Result<Self> {
        match self {
            Self::U8(pred) => t.map2(&WCond(pred, layout), t_l, f, f_l),
            Self::U32(pred) => t.map2(&WCond(pred, layout), t_l, f, f_l),
            Self::I16(pred) => t.map2(&WCond(pred, layout), t_l, f, f_l),
            Self::I32(pred) => t.map2(&WCond(pred, layout), t_l, f, f_l),
            Self::I64(pred) => t.map2(&WCond(pred, layout), t_l, f, f_l),
            _ => Err(Error::UnsupportedDTypeForOp(self.dtype(), "where-cond")),
        }
    }

    pub fn conv1d(
        &self,
        l: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &crate::conv::ParamsConv1D,
    ) -> Result<Self> {
        CpuExecutor::current()?.run(|| self.conv1d_on_pool(l, kernel, kernel_l, params))
    }

    /// [`CpuStorage::conv1d`] on the thread pool it runs on.
    fn conv1d_on_pool(
        &self,
        l: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &crate::conv::ParamsConv1D,
    ) -> Result<Self> {
        let op = Im2Col1D {
            l_k: params.k_size,
            padding: params.padding,
            stride: params.stride,
            dilation: params.dilation,
        };
        let col = self.map1(&op, l)?;
        let b = params.b_size;
        let n = params.c_out;
        let l_out = params.l_out();
        let k = op.l_k * params.c_in;
        let m = l_out;
        let col_l = Layout::contiguous((b, m, k));
        // The matmul views the kernel as rows of (n, k) from its start offset, which a
        // contiguous kernel provides; any other kernel is copied into one first.
        let kernel_c;
        let (kernel, kernel_offset) = if kernel_l.is_contiguous() {
            (kernel, kernel_l.start_offset())
        } else {
            // SAFETY: `copy_strided_src` below writes every element of the copy before it is read.
            let mut copy = unsafe { Self::alloc_uninit(kernel_l.shape(), kernel.dtype())? };
            kernel.copy_strided_src(&mut copy, 0, kernel_l)?;
            kernel_c = copy;
            (&kernel_c, 0)
        };
        let kernel_l = Layout::contiguous_with_offset((1, n, k), kernel_offset)
            .transpose(1, 2)?
            .broadcast_as((b, k, n))?;
        let res = col.matmul(kernel, (b, m, n, k), &col_l, &kernel_l)?;
        let res_l = Layout::contiguous((b, l_out, params.c_out)).transpose(1, 2)?;
        // SAFETY: `copy_strided_src` below writes every element of the result before it is read.
        let mut res_t = unsafe { Self::alloc_uninit(res_l.shape(), res.dtype())? };
        res.copy_strided_src(&mut res_t, 0, &res_l)?;
        Ok(res_t)
    }

    pub fn conv_transpose1d(
        &self,
        l: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &crate::conv::ParamsConvTranspose1D,
    ) -> Result<Self> {
        CpuExecutor::current()?.run(|| self.conv_transpose1d_on_pool(l, kernel, kernel_l, params))
    }

    /// [`CpuStorage::conv_transpose1d`] on the thread pool it runs on.
    fn conv_transpose1d_on_pool(
        &self,
        l: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &crate::conv::ParamsConvTranspose1D,
    ) -> Result<Self> {
        let can_use_col2im = kernel_l.is_contiguous()
            && params.dilation == 1
            && params.padding == 0
            && params.output_padding == 0;
        if can_use_col2im {
            let (b_size, c_in, l_in) = l.shape().dims3()?;
            let (c_in2, c_out, k_size) = kernel_l.shape().dims3()?;
            if c_in != c_in2 {
                crate::bail!(
                    "convtr1d: shape mismatch on c_in {:?} {:?}",
                    l.shape(),
                    kernel_l.shape()
                )
            }
            let col = {
                // This merges the last two dimensions of the kernel together.
                let kernel_l_mm = Layout::new(
                    (b_size, c_in, k_size * c_out).into(),
                    vec![0, k_size * c_out, 1],
                    kernel_l.start_offset(),
                );
                self.matmul(
                    kernel,
                    (
                        b_size,
                        /* m */ l_in,
                        /* n */ c_out * k_size,
                        /* k */ c_in,
                    ),
                    &l.transpose(1, 2)?,
                    &kernel_l_mm,
                )?
            };
            let col_l = Layout::contiguous((b_size, l_in, c_out, k_size));
            col.map1(
                &Col2Im1D {
                    stride: params.stride,
                },
                &col_l,
            )
        } else {
            self.map2(&ConvTranspose1D(params), l, kernel, kernel_l)
        }
    }

    pub fn conv2d(
        &self,
        l: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &crate::conv::ParamsConv2D,
    ) -> Result<Self> {
        CpuExecutor::current()?.run(|| self.conv2d_on_pool(l, kernel, kernel_l, params))
    }

    /// [`CpuStorage::conv2d`] on the thread pool it runs on.
    fn conv2d_on_pool(
        &self,
        l: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &crate::conv::ParamsConv2D,
    ) -> Result<Self> {
        self.map2(&Conv2D(params), l, kernel, kernel_l)
    }

    pub fn conv_transpose2d(
        &self,
        l: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &crate::conv::ParamsConvTranspose2D,
    ) -> Result<Self> {
        CpuExecutor::current()?.run(|| self.conv_transpose2d_on_pool(l, kernel, kernel_l, params))
    }

    /// [`CpuStorage::conv_transpose2d`] on the thread pool it runs on.
    fn conv_transpose2d_on_pool(
        &self,
        l: &Layout,
        kernel: &Self,
        kernel_l: &Layout,
        params: &crate::conv::ParamsConvTranspose2D,
    ) -> Result<Self> {
        self.map2(&ConvTranspose2D(params), l, kernel, kernel_l)
    }

    pub fn index_select(&self, ids: &Self, l: &Layout, ids_l: &Layout, dim: usize) -> Result<Self> {
        match ids {
            Self::U8(ids) => self.map1(&IndexSelect { ids, ids_l, dim }, l),
            Self::U32(ids) => self.map1(&IndexSelect { ids, ids_l, dim }, l),
            Self::I64(ids) => self.map1(&IndexSelect { ids, ids_l, dim }, l),
            _ => Err(Error::UnsupportedDTypeForOp(self.dtype(), "index-select").bt()),
        }
    }

    pub fn gather(&self, l: &Layout, ids: &Self, ids_l: &Layout, dim: usize) -> Result<Self> {
        match ids {
            Self::U8(ids) => self.map1(&Gather { ids, ids_l, dim }, l),
            Self::U32(ids) => self.map1(&Gather { ids, ids_l, dim }, l),
            Self::I64(ids) => self.map1(&Gather { ids, ids_l, dim }, l),
            _ => Err(Error::UnsupportedDTypeForOp(self.dtype(), "gather").bt()),
        }
    }

    pub fn scatter_set(
        &mut self,
        l: &Layout,
        ids: &Self,
        ids_l: &Layout,
        src: &Self,
        src_l: &Layout,
        dim: usize,
    ) -> Result<()> {
        match ids {
            Self::U8(ids) => {
                self.map2_in_place(&Scatter::<_, Set>::new(ids, ids_l, dim), l, src, src_l)
            }
            Self::U32(ids) => {
                self.map2_in_place(&Scatter::<_, Set>::new(ids, ids_l, dim), l, src, src_l)
            }
            Self::I64(ids) => {
                self.map2_in_place(&Scatter::<_, Set>::new(ids, ids_l, dim), l, src, src_l)
            }
            _ => Err(Error::UnsupportedDTypeForOp(self.dtype(), "scatter").bt()),
        }
    }

    pub fn scatter_add_set(
        &mut self,
        l: &Layout,
        ids: &Self,
        ids_l: &Layout,
        src: &Self,
        src_l: &Layout,
        dim: usize,
    ) -> Result<()> {
        match ids {
            Self::U8(ids) => {
                self.map2_in_place(&Scatter::<_, Add>::new(ids, ids_l, dim), l, src, src_l)
            }
            Self::U32(ids) => {
                self.map2_in_place(&Scatter::<_, Add>::new(ids, ids_l, dim), l, src, src_l)
            }
            Self::I16(ids) => {
                self.map2_in_place(&Scatter::<_, Add>::new(ids, ids_l, dim), l, src, src_l)
            }
            Self::I32(ids) => {
                self.map2_in_place(&Scatter::<_, Add>::new(ids, ids_l, dim), l, src, src_l)
            }
            Self::I64(ids) => {
                self.map2_in_place(&Scatter::<_, Add>::new(ids, ids_l, dim), l, src, src_l)
            }
            _ => Err(Error::UnsupportedDTypeForOp(self.dtype(), "scatter-add").bt()),
        }
    }

    pub fn index_add(
        &self,
        l: &Layout,
        ids: &Self,
        ids_l: &Layout,
        src: &Self,
        src_l: &Layout,
        dim: usize,
    ) -> Result<Self> {
        match ids {
            Self::U8(ids) => {
                let ids = match ids_l.contiguous_offsets() {
                    Some((a, b)) => &ids[a..b],
                    None => Err(Error::RequiresContiguous { op: "index-add" }.bt())?,
                };
                self.map2(&IndexAdd { ids, dim }, l, src, src_l)
            }
            Self::U32(ids) => {
                let ids = match ids_l.contiguous_offsets() {
                    Some((a, b)) => &ids[a..b],
                    None => Err(Error::RequiresContiguous { op: "index-add" }.bt())?,
                };
                self.map2(&IndexAdd { ids, dim }, l, src, src_l)
            }
            Self::I16(ids) => {
                let ids = match ids_l.contiguous_offsets() {
                    Some((a, b)) => &ids[a..b],
                    None => Err(Error::RequiresContiguous { op: "index-add" }.bt())?,
                };
                self.map2(&IndexAdd { ids, dim }, l, src, src_l)
            }
            Self::I32(ids) => {
                let ids = match ids_l.contiguous_offsets() {
                    Some((a, b)) => &ids[a..b],
                    None => Err(Error::RequiresContiguous { op: "index-add" }.bt())?,
                };
                self.map2(&IndexAdd { ids, dim }, l, src, src_l)
            }
            Self::I64(ids) => {
                let ids = match ids_l.contiguous_offsets() {
                    Some((a, b)) => &ids[a..b],
                    None => Err(Error::RequiresContiguous { op: "index-add" }.bt())?,
                };
                self.map2(&IndexAdd { ids, dim }, l, src, src_l)
            }
            _ => Err(Error::UnsupportedDTypeForOp(self.dtype(), "index-add").bt()),
        }
    }

    pub fn matmul(
        &self,
        rhs: &Self,
        bmnk: (usize, usize, usize, usize),
        lhs_l: &Layout,
        rhs_l: &Layout,
    ) -> Result<Self> {
        self.map2(&MatMul(bmnk), lhs_l, rhs, rhs_l)
    }

    pub fn const_set(&mut self, s: crate::scalar::Scalar, l: &Layout) -> Result<()> {
        use crate::scalar::Scalar;
        fn set<T: crate::WithDType>(src: &mut [T], l: &Layout, s: T) {
            match l.strided_blocks() {
                crate::StridedBlocks::SingleBlock { start_offset, len } => {
                    src[start_offset..start_offset + len].fill(s)
                }
                crate::StridedBlocks::UniformBlocks {
                    start_offset,
                    block_len,
                    count,
                    src_stride,
                } => {
                    for i in 0..count {
                        let start = start_offset + i * src_stride;
                        src[start..start + block_len].fill(s)
                    }
                }
                crate::StridedBlocks::MultipleBlocks {
                    block_start_index,
                    block_len: 1,
                } => {
                    for src_index in block_start_index {
                        src[src_index] = s
                    }
                }
                crate::StridedBlocks::MultipleBlocks {
                    block_start_index,
                    block_len,
                } => {
                    for src_index in block_start_index {
                        src[src_index..src_index + block_len].fill(s)
                    }
                }
            }
        }
        match (self, s) {
            (Self::BF16(storage), Scalar::BF16(v)) => set(storage, l, v),
            (Self::F16(storage), Scalar::F16(v)) => set(storage, l, v),
            (Self::F32(storage), Scalar::F32(v)) => set(storage, l, v),
            (Self::F64(storage), Scalar::F64(v)) => set(storage, l, v),
            (Self::U8(storage), Scalar::U8(v)) => set(storage, l, v),
            (Self::U32(storage), Scalar::U32(v)) => set(storage, l, v),
            (Self::I16(storage), Scalar::I16(v)) => set(storage, l, v),
            (Self::I32(storage), Scalar::I32(v)) => set(storage, l, v),
            (Self::I64(storage), Scalar::I64(v)) => set(storage, l, v),
            (Self::F8E4M3(storage), Scalar::F8E4M3(v)) => set(storage, l, v),
            // No scalar is an F4 element, and no layout addresses one.
            (Self::F4(_), _) => Err(Error::UnsupportedDTypeForOp(DType::F4, "const_set").bt())?,
            // No scalar holds an I8 or E8M0 element.
            (Self::I8(_), _) => Err(Error::UnsupportedDTypeForOp(DType::I8, "const_set").bt())?,
            (Self::F8E8M0(_), _) => {
                Err(Error::UnsupportedDTypeForOp(DType::F8E8M0, "const_set").bt())?
            }
            (st, s) => crate::bail!(
                "const_set dtype mismatch, expected {:?} but got {:?}",
                st.dtype(),
                s
            ),
        }
        Ok(())
    }
}
